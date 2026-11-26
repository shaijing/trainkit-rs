use std::collections::{HashSet, VecDeque};

use anyhow::{Context, Result, ensure};
use tch::{Kind, Tensor, nn, no_grad};

use super::checkpoint::{CheckpointState, MomentumMetadata};
use super::{Optimizer, validate_new_params};

/// Shape-based scaling for the orthogonal update. Weight decay uses the base LR.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MuonLrAdjustment {
    /// Scale by sqrt(max(1, rows / columns)).
    #[default]
    Original,
    /// Scale by 0.2 * sqrt(max(rows, columns)).
    MatchRmsAdamW,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct MuonConfig {
    pub lr: f64,
    pub weight_decay: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: (f64, f64, f64),
    pub ns_steps: usize,
    pub eps: f64,
    pub lr_adjustment: MuonLrAdjustment,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.775, 2.0315),
            ns_steps: 5,
            eps: 1e-7,
            lr_adjustment: MuonLrAdjustment::Original,
        }
    }
}

impl MuonConfig {
    /// Selects all currently trainable matrix and convolution weights.
    /// Use [Muon::new] to exclude particular matrices, such as embeddings or heads.
    pub fn build(self, vars: &nn::VarStore) -> Result<Muon> {
        Muon::new(
            vars.trainable_variables()
                .into_iter()
                .filter(|p| p.requires_grad() && p.dim() >= 2),
            self,
        )
    }
}

struct Parameter {
    tensor: Tensor,
    momentum_buffer: Option<Tensor>,
}

/// Restore into an optimizer built with the same parameter order as the source.
#[derive(Debug)]
pub struct MuonState {
    pub config: MuonConfig,
    pub momentum_buffers: Vec<Option<Tensor>>,
    pub additional_groups: Vec<MuonGroupState>,
}

/// Configuration and momentum for an appended parameter group.
#[derive(Debug)]
pub struct MuonGroupState {
    pub config: MuonConfig,
    pub momentum_buffers: Vec<Option<Tensor>>,
}

impl CheckpointState for MuonState {
    type Metadata = Vec<MomentumMetadata<MuonConfig>>;

    fn kind() -> String {
        "muon".into()
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        std::iter::once(MuonGroupState {
            config: self.config,
            momentum_buffers: self.momentum_buffers,
        })
        .chain(self.additional_groups)
        .map(|group| MomentumMetadata::encode(group.config, group.momentum_buffers, tensors))
        .collect()
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        let mut groups = metadata.into_iter();
        let first = groups
            .next()
            .context("checkpoint has no Muon parameter groups")?;
        let (config, momentum_buffers) = first.decode(tensors)?;
        let additional_groups = groups
            .map(|group| {
                let (config, momentum_buffers) = group.decode(tensors)?;
                Ok(MuonGroupState {
                    config,
                    momentum_buffers,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config,
            momentum_buffers,
            additional_groups,
        })
    }
}

/// Muon for dense matrix and convolution weights.
///
/// Convolution weights are flattened to [output channels, remaining dimensions]
/// for orthogonalization. Pass biases and normalization gains to a separate
/// optimizer. Construct this optimizer after setting the model device and dtype.
pub struct Muon {
    groups: Vec<Group>,
}

struct Group {
    config: MuonConfig,
    params: Vec<Parameter>,
}

impl Group {
    fn new(params: impl IntoIterator<Item = Tensor>, config: MuonConfig) -> Result<Self> {
        validate_config(config)?;

        let mut selected = Vec::new();
        let mut seen = HashSet::new();
        for tensor in params {
            ensure!(
                tensor.defined() && tensor.requires_grad() && tensor.is_leaf(),
                "Muon parameters must be trainable leaf tensors"
            );
            ensure!(
                tensor.dim() >= 2 && tensor.numel() > 0,
                "Muon parameters must be nonempty and have at least two dimensions"
            );
            ensure!(
                matches!(
                    tensor.kind(),
                    Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double
                ) && !tensor.is_sparse(),
                "Muon parameters must be dense floating-point tensors"
            );
            ensure!(
                seen.insert((tensor.device(), tensor.data_ptr())),
                "duplicate Muon parameter"
            );
            selected.push(Parameter {
                tensor,
                momentum_buffer: None,
            });
        }
        ensure!(!selected.is_empty(), "Muon requires at least one parameter");
        Ok(Self {
            config,
            params: selected,
        })
    }
}

impl Muon {
    /// Takes the tensor handles of the weights to optimize in group zero.
    pub fn new(params: impl IntoIterator<Item = Tensor>, config: MuonConfig) -> Result<Self> {
        Ok(Self {
            groups: vec![Group::new(params, config)?],
        })
    }

    pub fn set_lr(&mut self, lr: f64) -> Result<()> {
        self.set_lr_group(0, lr)
    }

    /// Zeros existing gradient buffers, using tch's tensor-level semantics.
    pub fn zero_grad(&mut self) {
        for param in self.groups.iter_mut().flat_map(|group| &mut group.params) {
            param.tensor.zero_grad();
        }
    }

    pub fn backward_step(&mut self, loss: &Tensor) -> Result<()> {
        self.zero_grad();
        loss.f_backward()?;
        self.step()
    }

    /// Updates the selected parameters from their accumulated gradients.
    pub fn step(&mut self) -> Result<()> {
        no_grad(|| {
            let gradients = self
                .groups
                .iter()
                .flat_map(|group| &group.params)
                .map(|param| {
                    let gradient = param.tensor.grad();
                    if !param.tensor.requires_grad() || !gradient.defined() {
                        return Ok(None);
                    }
                    ensure!(!gradient.is_sparse(), "Muon requires dense gradients");
                    Ok(Some(gradient))
                })
                .collect::<Result<Vec<_>>>()?;

            let params = self
                .groups
                .iter_mut()
                .flat_map(|group| group.params.iter_mut().map(|param| (param, group.config)));
            for ((param, config), gradient) in params.zip(gradients) {
                let Some(gradient) = gradient else {
                    continue;
                };
                let buffer = match &param.momentum_buffer {
                    Some(buffer) => buffer.f_lerp(&gradient, 1.0 - config.momentum)?,
                    None => gradient
                        .f_zeros_like()?
                        .f_lerp(&gradient, 1.0 - config.momentum)?,
                };
                let direction = if config.nesterov {
                    gradient.f_lerp(&buffer, config.momentum)?
                } else {
                    buffer.shallow_clone()
                };
                let shape = param.tensor.size();
                let rows = shape[0];
                let matrix = direction.f_reshape([rows, -1])?;
                let columns = matrix.size()[1];
                let scale = match config.lr_adjustment {
                    MuonLrAdjustment::Original => (rows as f64 / columns as f64).max(1.0).sqrt(),
                    MuonLrAdjustment::MatchRmsAdamW => 0.2 * (rows.max(columns) as f64).sqrt(),
                };
                let update = orthogonalize(matrix, rows > columns, config)?.f_reshape(&shape)?;
                let update_kind = match param.tensor.kind() {
                    Kind::Double => Kind::Double,
                    _ => Kind::Float,
                };
                let delta = update
                    .f_to_kind(update_kind)?
                    .f_mul_scalar(-config.lr * scale)?;
                let decayed = param
                    .tensor
                    .f_mul_scalar(1.0 - config.lr * config.weight_decay)?;
                param.tensor.f_copy_(&decayed.f_add(&delta)?)?;
                param.momentum_buffer = Some(buffer);
            }
            Ok(())
        })
    }
}

impl Optimizer for Muon {
    type State = MuonState;
    type GroupConfig = MuonConfig;

    fn add_param_group(&mut self, params: Vec<Tensor>, config: MuonConfig) -> Result<usize> {
        let group = Group::new(params, config)?;
        let tensors: Vec<_> = group
            .params
            .iter()
            .map(|param| param.tensor.shallow_clone())
            .collect();
        validate_new_params(self.trainable_variables(), &tensors)?;
        let index = self.groups.len();
        self.groups.push(group);
        Ok(index)
    }

    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        validate_lr(lr)?;
        let group = self
            .groups
            .get_mut(group)
            .ok_or_else(|| anyhow::anyhow!("unknown Muon parameter group {group}"))?;
        group.config.lr = lr;
        Ok(())
    }

    fn zero_grad(&mut self) {
        Muon::zero_grad(self);
    }

    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let loss = if let Some(loss_fn) = loss_fn {
            self.zero_grad();
            let loss = loss_fn()?;
            loss.f_backward()?;
            Some(loss.f_detach()?)
        } else {
            None
        };
        Muon::step(self)?;
        Ok(loss)
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        self.groups
            .iter()
            .flat_map(|group| &group.params)
            .map(|param| param.tensor.shallow_clone())
            .collect()
    }

    fn state_dict(&self) -> Result<Self::State> {
        let first = self.groups[0].state()?;
        let additional_groups = self.groups[1..]
            .iter()
            .map(Group::state)
            .collect::<Result<_>>()?;
        Ok(MuonState {
            config: first.config,
            momentum_buffers: first.momentum_buffers,
            additional_groups,
        })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            self.groups.len() - 1 == state.additional_groups.len(),
            "Muon parameter group count mismatch"
        );
        let saved_groups = std::iter::once((state.config, &state.momentum_buffers)).chain(
            state
                .additional_groups
                .iter()
                .map(|group| (group.config, &group.momentum_buffers)),
        );
        let restored = self
            .groups
            .iter()
            .zip(saved_groups)
            .map(|(group, (config, buffers))| {
                validate_config(config)?;
                Ok((config, group.restore_buffers(buffers)?))
            })
            .collect::<Result<Vec<_>>>()?;
        for (group, (config, buffers)) in self.groups.iter_mut().zip(restored) {
            group.config = config;
            for (param, buffer) in group.params.iter_mut().zip(buffers) {
                param.momentum_buffer = buffer;
            }
        }
        Ok(())
    }
}

impl Group {
    fn state(&self) -> Result<MuonGroupState> {
        let momentum_buffers = self
            .params
            .iter()
            .map(|param| {
                param
                    .momentum_buffer
                    .as_ref()
                    .map(Tensor::f_detach_copy)
                    .transpose()
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok(MuonGroupState {
            config: self.config,
            momentum_buffers,
        })
    }

    fn restore_buffers(&self, buffers: &[Option<Tensor>]) -> Result<Vec<Option<Tensor>>> {
        ensure!(
            buffers.len() == self.params.len(),
            "Muon parameter count mismatch"
        );
        self.params
            .iter()
            .zip(buffers)
            .enumerate()
            .map(|(index, (param, buffer))| {
                let Some(buffer) = buffer else {
                    return Ok(None);
                };
                ensure!(
                    buffer.defined()
                        && !buffer.is_sparse()
                        && buffer.size() == param.tensor.size()
                        && buffer.kind() == param.tensor.kind(),
                    "invalid Muon momentum buffer for parameter {index}"
                );
                Ok(Some(
                    buffer
                        .f_detach()?
                        .f_detach_copy()?
                        .f_to_device(param.tensor.device())?,
                ))
            })
            .collect()
    }
}

fn validate_config(config: MuonConfig) -> Result<()> {
    validate_lr(config.lr)?;
    ensure!(
        config.weight_decay.is_finite() && config.weight_decay >= 0.0,
        "Muon weight decay must be finite and non-negative"
    );
    ensure!(
        (0.0..1.0).contains(&config.momentum),
        "Muon momentum must be in [0, 1)"
    );
    ensure!(
        (1..100).contains(&config.ns_steps),
        "Muon Newton–Schulz steps must be between 1 and 99"
    );
    let (a, b, c) = config.ns_coefficients;
    ensure!(
        [a, b, c].into_iter().all(f64::is_finite),
        "Muon Newton–Schulz coefficients must be finite"
    );
    ensure!(
        config.eps.is_finite() && config.eps > 0.0,
        "Muon epsilon must be finite and positive"
    );
    Ok(())
}

fn validate_lr(lr: f64) -> Result<()> {
    ensure!(
        lr.is_finite() && lr >= 0.0,
        "Muon learning rate must be finite and non-negative"
    );
    Ok(())
}

fn orthogonalize(matrix: Tensor, transpose: bool, config: MuonConfig) -> Result<Tensor> {
    let mut x = matrix.f_to_kind(Kind::BFloat16)?;
    if transpose {
        x = x.f_transpose(0, 1)?;
    }
    x = x.f_div(&x.f_norm()?.f_clamp_min(config.eps)?)?;

    // tch's addmm has fixed alpha and beta. Accumulate the scaled products in
    // float and round each polynomial result back to BF16, as in PyTorch Muon.
    let (a, b, c) = config.ns_coefficients;
    for _ in 0..config.ns_steps {
        let gram = x.f_mm(&x.f_transpose(0, 1)?)?.f_to_kind(Kind::Float)?;
        let polynomial = gram
            .f_mul_scalar(b)?
            .f_addmm(&gram.f_mul_scalar(c)?, &gram)?
            .f_to_kind(Kind::BFloat16)?
            .f_to_kind(Kind::Float)?;
        let x_float = x.f_to_kind(Kind::Float)?;
        x = x_float
            .f_mul_scalar(a)?
            .f_addmm(&polynomial, &x_float)?
            .f_to_kind(Kind::BFloat16)?;
    }

    if transpose {
        x = x.f_transpose(0, 1)?;
    }
    Ok(x)
}
