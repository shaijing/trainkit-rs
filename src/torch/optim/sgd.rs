use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{Result, ensure};
use tch::{Tensor, nn, no_grad};

use super::super::foreach;
use super::checkpoint::{CheckpointState, MomentumMetadata};
use super::{Optimizer, foreach_enabled, fused, validate_new_params, var_store_groups};

/// Options for one SGD parameter group.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct SgdConfig {
    pub lr: f64,
    pub momentum: f64,
    pub dampening: f64,
    pub weight_decay: f64,
    pub nesterov: bool,
    pub maximize: bool,
    /// `Some(true)` enables foreach, `Some(false)` disables it, and `None` selects it on CUDA.
    pub foreach: Option<bool>,
    /// Use ATen fused updates where supported, with the normal foreach setting as fallback.
    #[serde(default)]
    pub fused: bool,
}

impl Default for SgdConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            momentum: 0.0,
            dampening: 0.0,
            weight_decay: 0.0,
            nesterov: false,
            maximize: false,
            foreach: None,
            fused: false,
        }
    }
}

impl SgdConfig {
    fn validate(self) -> Result<()> {
        for (name, value) in [
            ("learning rate", self.lr),
            ("momentum", self.momentum),
            ("weight decay", self.weight_decay),
        ] {
            ensure!(
                value.is_finite() && value >= 0.0,
                "SGD {name} must be finite and non-negative"
            );
        }
        ensure!(self.dampening.is_finite(), "SGD dampening must be finite");
        ensure!(
            !self.nesterov || (self.momentum > 0.0 && self.dampening == 0.0),
            "Nesterov SGD requires positive momentum and zero dampening"
        );
        Ok(())
    }
}

#[derive(Debug)]
pub struct SgdGroupState {
    pub config: SgdConfig,
    pub momentum_buffers: Vec<Option<Tensor>>,
}

/// Restore with the same group and parameter ordering. Save weights separately.
#[derive(Debug)]
pub struct SgdState {
    pub groups: Vec<SgdGroupState>,
}

impl CheckpointState for SgdState {
    type Metadata = Vec<MomentumMetadata<SgdConfig>>;

    fn kind() -> String {
        "sgd".into()
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        self.groups
            .into_iter()
            .map(|group| MomentumMetadata::encode(group.config, group.momentum_buffers, tensors))
            .collect()
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        let groups = metadata
            .into_iter()
            .map(|group| {
                let (config, momentum_buffers) = group.decode(tensors)?;
                Ok(SgdGroupState {
                    config,
                    momentum_buffers,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { groups })
    }
}

struct Parameter {
    tensor: Tensor,
    momentum_buffer: Option<Tensor>,
}

struct Group {
    config: SgdConfig,
    params: Vec<Parameter>,
}

/// Stochastic gradient descent for dense floating-point gradients.
pub struct Sgd {
    groups: Vec<Group>,
}

impl Sgd {
    /// Builds a single group from the supplied parameters.
    pub fn new(params: impl IntoIterator<Item = Tensor>, config: SgdConfig) -> Result<Self> {
        Self::with_groups([(params.into_iter().collect(), config)])
    }

    /// Uses the VarStore's group indices and parameter registration order.
    /// Empty intermediate groups preserve their index.
    pub fn build(vars: &nn::VarStore, config: SgdConfig) -> Result<Self> {
        Self::with_groups(var_store_groups(vars, config)?)
    }

    /// Group indices and checkpoint order follow the iterator order.
    pub fn with_groups(groups: impl IntoIterator<Item = (Vec<Tensor>, SgdConfig)>) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut selected = Vec::new();
        for (tensors, config) in groups {
            config.validate()?;
            let mut params = Vec::new();
            for tensor in tensors {
                ensure!(
                    tensor.defined()
                        && tensor.requires_grad()
                        && tensor.is_leaf()
                        && tensor.is_floating_point()
                        && !tensor.is_sparse(),
                    "SGD requires dense floating-point trainable leaf tensors"
                );
                ensure!(
                    tensor.numel() == 0 || seen.insert((tensor.device(), tensor.data_ptr())),
                    "duplicate SGD parameter"
                );
                params.push(Parameter {
                    tensor,
                    momentum_buffer: None,
                });
            }
            selected.push(Group { config, params });
        }
        ensure!(
            selected.iter().any(|group| !group.params.is_empty()),
            "SGD requires at least one parameter"
        );
        Ok(Self { groups: selected })
    }

    /// Changes the foreach setting for every existing parameter group.
    pub fn set_foreach(&mut self, enabled: Option<bool>) {
        for group in &mut self.groups {
            group.config.foreach = enabled;
        }
    }

    /// Changes the fused setting for every existing parameter group.
    pub fn set_fused(&mut self, enabled: bool) {
        for group in &mut self.groups {
            group.config.fused = enabled;
        }
    }

    pub fn backward_step(&mut self, loss: &Tensor) -> Result<()> {
        self.zero_grad();
        loss.f_backward()?;
        self.update()
    }

    fn update(&mut self) -> Result<()> {
        no_grad(|| {
            for param in self.groups.iter().flat_map(|group| &group.params) {
                let grad = param.tensor.grad();
                ensure!(
                    !param.tensor.requires_grad() || !grad.defined() || !grad.is_sparse(),
                    "SGD requires dense gradients"
                );
            }
            for group in &mut self.groups {
                let mut batches = HashMap::<_, Vec<_>>::new();
                let mut fused_batches = HashMap::<_, Vec<_>>::new();
                for param in &mut group.params {
                    let grad = param.tensor.grad();
                    if param.tensor.requires_grad() && grad.defined() {
                        let device = param.tensor.device();
                        if group.config.fused
                            && fused::eligible(&param.tensor, &grad)
                            && param
                                .momentum_buffer
                                .as_ref()
                                .is_none_or(Tensor::is_contiguous)
                        {
                            let first_step =
                                group.config.momentum != 0.0 && param.momentum_buffer.is_none();
                            fused_batches
                                .entry((device, param.tensor.kind(), first_step))
                                .or_default()
                                .push((param, grad));
                        } else if foreach_enabled(group.config.foreach, device) {
                            batches
                                .entry((device, param.tensor.kind()))
                                .or_default()
                                .push((param, grad));
                        } else {
                            param.update(grad, group.config)?;
                        }
                    }
                }
                for ((_, _, first_step), batch) in fused_batches {
                    update_fused(batch, group.config, first_step)?;
                }
                for batch in batches.into_values() {
                    update_foreach(batch, group.config)?;
                }
            }
            Ok(())
        })
    }
}

fn update_fused(
    batch: Vec<(&mut Parameter, Tensor)>,
    config: SgdConfig,
    first_step: bool,
) -> Result<()> {
    let (parameters, grads): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
    let tensors: Vec<_> = parameters
        .iter()
        .map(|param| param.tensor.shallow_clone())
        .collect();
    let mut buffers = Vec::new();
    if config.momentum != 0.0 {
        buffers.reserve(parameters.len());
        for param in &parameters {
            buffers.push(match &param.momentum_buffer {
                Some(buffer) => buffer.shallow_clone(),
                None => param.tensor.f_empty_like()?,
            });
        }
    }
    fused::sgd(&tensors, &grads, &buffers, config, first_step)?;
    for (param, buffer) in parameters.into_iter().zip(buffers) {
        param.momentum_buffer = Some(buffer);
    }
    Ok(())
}

fn update_foreach(batch: Vec<(&mut Parameter, Tensor)>, config: SgdConfig) -> Result<()> {
    let (parameters, mut grads): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
    let mut tensors: Vec<_> = parameters
        .iter()
        .map(|param| param.tensor.shallow_clone())
        .collect();
    if config.maximize {
        grads = foreach::neg(&grads)?;
    }
    if config.weight_decay != 0.0 {
        grads = foreach::add(&grads, &tensors, config.weight_decay)?;
    }
    if config.momentum == 0.0 {
        return foreach::add_(&mut tensors, &grads, -config.lr);
    }

    let mut existing = Vec::new();
    let mut existing_grads = Vec::new();
    let mut buffers = Vec::with_capacity(parameters.len());
    for (param, grad) in parameters.iter().zip(&grads) {
        let buffer = if let Some(buffer) = &param.momentum_buffer {
            existing.push(buffer.shallow_clone());
            existing_grads.push(grad.shallow_clone());
            buffer.shallow_clone()
        } else {
            grad.f_detach_copy()?
        };
        buffers.push(buffer);
    }
    foreach::mul_scalar_(&mut existing, config.momentum)?;
    foreach::add_(&mut existing, &existing_grads, 1.0 - config.dampening)?;
    if config.nesterov {
        let direction = foreach::add(&grads, &buffers, config.momentum)?;
        foreach::add_(&mut tensors, &direction, -config.lr)?;
    } else {
        foreach::add_(&mut tensors, &buffers, -config.lr)?;
    }
    for (param, buffer) in parameters.into_iter().zip(buffers) {
        param.momentum_buffer = Some(buffer);
    }
    Ok(())
}

impl Parameter {
    fn update(&mut self, mut grad: Tensor, config: SgdConfig) -> Result<()> {
        if config.maximize {
            grad = grad.f_neg()?;
        }
        if config.weight_decay != 0.0 {
            grad = grad.f_add(&self.tensor.f_mul_scalar(config.weight_decay)?)?;
        }
        let mut next_buffer = None;
        let direction = if config.momentum == 0.0 {
            grad
        } else {
            let buffer = match &self.momentum_buffer {
                Some(previous) => previous
                    .f_mul_scalar(config.momentum)?
                    .f_add(&grad.f_mul_scalar(1.0 - config.dampening)?)?,
                None => grad.f_detach_copy()?,
            };
            let direction = if config.nesterov {
                grad.f_add(&buffer.f_mul_scalar(config.momentum)?)?
            } else {
                buffer.shallow_clone()
            };
            next_buffer = Some(buffer);
            direction
        };
        let _ = self.tensor.f_add_(&direction.f_mul_scalar(-config.lr)?)?;
        if next_buffer.is_some() {
            self.momentum_buffer = next_buffer;
        }
        Ok(())
    }
}

impl Optimizer for Sgd {
    type State = SgdState;
    type GroupConfig = SgdConfig;

    fn add_param_group(&mut self, params: Vec<Tensor>, config: Self::GroupConfig) -> Result<usize> {
        let mut candidate = Self::new(params, config)?;
        validate_new_params(self.trainable_variables(), &candidate.trainable_variables())?;
        let index = self.groups.len();
        self.groups.append(&mut candidate.groups);
        Ok(index)
    }

    /// Zeros existing buffers using tch tensor-level semantics.
    fn zero_grad(&mut self) {
        for param in self.groups.iter_mut().flat_map(|group| &mut group.params) {
            param.tensor.zero_grad();
        }
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        self.groups
            .iter()
            .flat_map(|group| &group.params)
            .map(|param| param.tensor.shallow_clone())
            .collect()
    }

    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        ensure!(
            lr.is_finite() && lr >= 0.0,
            "SGD learning rate must be finite and non-negative"
        );
        let group = self
            .groups
            .get_mut(group)
            .ok_or_else(|| anyhow::anyhow!("unknown SGD parameter group {group}"))?;
        group.config.lr = lr;
        Ok(())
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
        self.update()?;
        Ok(loss)
    }

    fn state_dict(&self) -> Result<Self::State> {
        let groups = self
            .groups
            .iter()
            .map(|group| {
                let momentum_buffers = group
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
                Ok(SgdGroupState {
                    config: group.config,
                    momentum_buffers,
                })
            })
            .collect::<Result<_>>()?;
        Ok(SgdState { groups })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            self.groups.len() == state.groups.len(),
            "SGD parameter group count mismatch"
        );
        let buffers = self.groups.iter().zip(&state.groups).enumerate().map(
            |(group_index, (group, saved))| -> Result<Vec<Option<Tensor>>> {
                saved.config.validate()?;
                ensure!(group.params.len() == saved.momentum_buffers.len(),
                    "SGD parameter count mismatch in group {group_index}");
                group.params.iter().zip(&saved.momentum_buffers).enumerate().map(
                    |(index, (param, buffer))| -> Result<Option<Tensor>> {
                        let Some(buffer) = buffer else { return Ok(None) };
                        ensure!(
                            buffer.defined() && !buffer.is_sparse()
                                && buffer.size() == param.tensor.size() && buffer.kind() == param.tensor.kind(),
                            "invalid SGD momentum buffer for group {group_index}, parameter {index}"
                        );
                        Ok(Some(buffer.f_detach()?.f_detach_copy()?.f_to_device(param.tensor.device())?))
                    },
                ).collect()
            },
        ).collect::<Result<Vec<_>>>()?;
        for ((group, saved), buffers) in self.groups.iter_mut().zip(&state.groups).zip(buffers) {
            group.config = saved.config;
            for (param, buffer) in group.params.iter_mut().zip(buffers) {
                param.momentum_buffer = buffer;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    fn scalar(value: f64) -> Result<Tensor> {
        Ok(Tensor::f_full([], value, (Kind::Double, Device::Cpu))?.set_requires_grad(true))
    }

    #[test]
    fn momentum_uses_undampened_first_gradient_and_resumes() -> Result<()> {
        let param = scalar(2.0)?;
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.5,
            dampening: 0.25,
            ..Default::default()
        };
        let mut original = Sgd::new([param.shallow_clone()], config)?;
        original.backward_step(&param.f_mul_scalar(3.0)?)?;

        let state = original.state_dict()?;
        let buffer = state.groups[0].momentum_buffers[0].as_ref().unwrap();
        assert_eq!(buffer.f_double_value(&[])?, 3.0);
        let restored_param = scalar(param.f_double_value(&[])?)?;
        let mut restored = Sgd::new([restored_param.shallow_clone()], SgdConfig::default())?;
        restored.load_state_dict(&state)?;
        original.backward_step(&param.f_mul_scalar(3.0)?)?;
        restored.backward_step(&restored_param.f_mul_scalar(3.0)?)?;
        assert!(param.f_equal(&restored_param)?);
        assert!((param.f_double_value(&[])? - 1.325).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn nesterov_maximize_and_weight_decay_use_group_learning_rates() -> Result<()> {
        let param = scalar(2.0)?;
        let unused = scalar(4.0)?;
        let config = SgdConfig {
            momentum: 0.5,
            weight_decay: 0.5,
            nesterov: true,
            maximize: true,
            ..Default::default()
        };
        let mut optimizer = Sgd::with_groups([
            (vec![unused.shallow_clone()], SgdConfig::default()),
            (vec![param.shallow_clone()], config),
        ])?;
        optimizer.set_lr_group(1, 0.1)?;
        let _ = optimizer.step(Some(&mut || Ok(param.f_mul_scalar(3.0)?)))?;
        assert!((param.f_double_value(&[])? - 2.3).abs() < 1e-12);
        assert_eq!(unused.f_double_value(&[])?, 4.0);
        assert!(optimizer.state_dict()?.groups[0].momentum_buffers[0].is_none());
        Ok(())
    }
    #[test]
    fn batched_sgd_handles_existing_and_first_momentum_updates() -> Result<()> {
        check_batch(Device::Cpu, false)?;
        check_batch(Device::Cpu, true)?;
        if tch::Cuda::is_available() {
            check_batch(Device::Cuda(0), false)?;
            check_batch(Device::Cuda(0), true)?;
        }
        Ok(())
    }

    fn check_batch(device: Device, fused: bool) -> Result<()> {
        let scalar = |value: f64| -> Result<Tensor> {
            Ok(Tensor::f_full([], value, (Kind::Double, device))?.set_requires_grad(true))
        };
        let first = scalar(2.0)?;
        let second = scalar(3.0)?;
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.5,
            dampening: 0.25,
            foreach: (device == Device::Cpu).then_some(true),
            fused,
            ..Default::default()
        };
        let mut optimizer = Sgd::new([first.shallow_clone(), second.shallow_clone()], config)?;
        optimizer.backward_step(&first.f_mul_scalar(3.0)?)?;
        optimizer.backward_step(&first.f_mul_scalar(3.0)?.f_add(&second.f_mul_scalar(4.0)?)?)?;
        assert!((first.f_double_value(&[])? - 1.325).abs() < 1e-12);
        assert!((second.f_double_value(&[])? - 2.6).abs() < 1e-12);
        Ok(())
    }
}
