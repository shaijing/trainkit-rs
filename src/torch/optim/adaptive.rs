//! Shared parameter-group and checkpoint handling for per-parameter algorithms.

use std::collections::VecDeque;

use anyhow::{Result, anyhow, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tch::{Tensor, nn, no_grad, with_grad};

use super::checkpoint::{CheckpointState, next_tensor};
use super::{Optimizer, validate_new_params, var_store_groups};

pub trait Algorithm: Copy + Serialize + DeserializeOwned {
    const NAME: &'static str;
    const COMPLEX: bool = true;
    const SPARSE_GRAD: bool = false;
    const DENSE_GRAD: bool = true;
    const EAGER_STATE: bool = false;

    fn lr(&mut self) -> &mut f64;
    fn validate(self) -> Result<()>;
    fn init(self, param: &Tensor) -> Result<Vec<Tensor>>;

    fn update(self, param: &Tensor, grad: &Tensor, state: &mut ParameterState) -> Result<Tensor>;
}

#[derive(Debug)]
pub struct ParameterState {
    pub step: u64,
    pub buffers: Vec<Tensor>,
    pub scalars: [f64; 2],
}

#[derive(Debug)]
pub struct AdaptiveGroupState<C> {
    pub config: C,
    pub params: Vec<Option<ParameterState>>,
}

#[derive(Debug)]
pub struct AdaptiveState<C> {
    pub groups: Vec<AdaptiveGroupState<C>>,
}

#[derive(Serialize, Deserialize)]
pub struct ParameterMetadata {
    step: u64,
    scalars: [f64; 2],
    buffers: usize,
}

impl<C: Algorithm> CheckpointState for AdaptiveState<C> {
    type Metadata = Vec<(C, Vec<Option<ParameterMetadata>>)>;

    fn kind() -> String {
        C::NAME.into()
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        self.groups
            .into_iter()
            .map(|group| {
                let params = group
                    .params
                    .into_iter()
                    .map(|state| {
                        state.map(|state| {
                            let buffers = state.buffers.len();
                            tensors.extend(state.buffers);
                            ParameterMetadata {
                                step: state.step,
                                scalars: state.scalars,
                                buffers,
                            }
                        })
                    })
                    .collect();
                (group.config, params)
            })
            .collect()
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        let mut groups = Vec::with_capacity(metadata.len());
        for (config, params) in metadata {
            let params = params
                .into_iter()
                .map(|state| {
                    state
                        .map(|state| {
                            ensure!(state.buffers <= tensors.len(), "missing optimizer buffers");
                            let buffers = (0..state.buffers)
                                .map(|_| next_tensor(tensors))
                                .collect::<Result<_>>()?;
                            Ok(ParameterState {
                                step: state.step,
                                buffers,
                                scalars: state.scalars,
                            })
                        })
                        .transpose()
                })
                .collect::<Result<_>>()?;
            groups.push(AdaptiveGroupState { config, params });
        }
        Ok(Self { groups })
    }
}

struct Parameter {
    tensor: Tensor,
    state: Option<ParameterState>,
}

struct Group<C> {
    config: C,
    params: Vec<Parameter>,
}

pub struct AdaptiveOptimizer<C> {
    groups: Vec<Group<C>>,
}

impl<C: Algorithm> AdaptiveOptimizer<C> {
    pub fn new(params: impl IntoIterator<Item = Tensor>, config: C) -> Result<Self> {
        Self::with_groups([(params.into_iter().collect(), config)])
    }

    pub fn build(vars: &nn::VarStore, config: C) -> Result<Self> {
        Self::with_groups(var_store_groups(vars, config)?)
    }

    pub fn with_groups(groups: impl IntoIterator<Item = (Vec<Tensor>, C)>) -> Result<Self> {
        let mut selected: Vec<Group<C>> = Vec::new();
        for (tensors, config) in groups {
            config.validate()?;
            validate_new_params(
                selected
                    .iter()
                    .flat_map(|g| &g.params)
                    .map(|p| p.tensor.shallow_clone()),
                &tensors,
            )?;
            let mut params = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                ensure!(
                    tensor.defined()
                        && tensor.requires_grad()
                        && tensor.is_leaf()
                        && (tensor.is_floating_point() || (C::COMPLEX && tensor.is_complex()))
                        && !tensor.is_sparse()
                        && !tensor.is_mkldnn(),
                    "{} requires dense floating-point trainable leaf tensors (complex where supported)",
                    C::NAME
                );
                let state = if C::EAGER_STATE {
                    Some(ParameterState {
                        step: 0,
                        buffers: no_grad(|| config.init(&real_view(&tensor)?))?,
                        scalars: [0.0; 2],
                    })
                } else {
                    None
                };
                params.push(Parameter { tensor, state });
            }
            selected.push(Group { config, params });
        }
        ensure!(
            selected.iter().any(|g| !g.params.is_empty()),
            "{} requires at least one parameter",
            C::NAME
        );
        Ok(Self { groups: selected })
    }

    pub fn backward_step(&mut self, loss: &Tensor) -> Result<()> {
        self.zero_grad();
        loss.f_backward()?;
        self.update()
    }

    pub(super) fn parameter_states(
        &self,
    ) -> impl Iterator<Item = (&Tensor, Option<&ParameterState>)> {
        self.groups
            .iter()
            .flat_map(|group| &group.params)
            .map(|param| (&param.tensor, param.state.as_ref()))
    }

    fn update(&mut self) -> Result<()> {
        no_grad(|| {
            for param in self.groups.iter().flat_map(|group| &group.params) {
                let grad = param.tensor.f_grad()?;
                if param.tensor.requires_grad() && grad.defined() {
                    ensure!(
                        if grad.is_sparse() {
                            C::SPARSE_GRAD && !param.tensor.is_complex()
                        } else {
                            C::DENSE_GRAD
                        },
                        "unsupported gradient layout for {}",
                        C::NAME
                    );
                    ensure!(
                        param.state.as_ref().is_none_or(|s| s.step < u64::MAX),
                        "optimizer step overflow"
                    );
                }
            }
            for group in &mut self.groups {
                for param in &mut group.params {
                    let grad = param.tensor.f_grad()?;
                    if !param.tensor.requires_grad() || !grad.defined() {
                        continue;
                    }
                    let mut value = real_view(&param.tensor)?;
                    let grad = real_view(&grad)?;
                    let mut state = if let Some(state) = &param.state {
                        ParameterState {
                            step: state.step + 1,
                            buffers: state.buffers.iter().map(Tensor::shallow_clone).collect(),
                            scalars: state.scalars,
                        }
                    } else {
                        ParameterState {
                            step: 1,
                            buffers: group.config.init(&value)?,
                            scalars: [0.0; 2],
                        }
                    };
                    let updated = group.config.update(&value, &grad, &mut state)?;
                    value.f_copy_(&updated)?;
                    param.state = Some(state);
                }
            }
            Ok(())
        })
    }
}

fn real_view(tensor: &Tensor) -> Result<Tensor> {
    if tensor.is_complex() {
        Ok(tensor.f_view_as_real()?)
    } else {
        Ok(tensor.shallow_clone())
    }
}

impl<C: Algorithm> Optimizer for AdaptiveOptimizer<C> {
    type State = AdaptiveState<C>;
    type GroupConfig = C;

    fn add_param_group(&mut self, params: Vec<Tensor>, config: C) -> Result<usize> {
        let mut candidate = Self::new(params, config)?;
        validate_new_params(self.trainable_variables(), &candidate.trainable_variables())?;
        let index = self.groups.len();
        self.groups.append(&mut candidate.groups);
        Ok(index)
    }

    fn zero_grad(&mut self) {
        for param in self.groups.iter_mut().flat_map(|g| &mut g.params) {
            param.tensor.zero_grad();
        }
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        self.groups
            .iter()
            .flat_map(|g| &g.params)
            .map(|p| p.tensor.shallow_clone())
            .collect()
    }

    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        nonnegative(&[("learning rate", lr)])?;
        let group = self
            .groups
            .get_mut(group)
            .ok_or_else(|| anyhow!("unknown optimizer parameter group {group}"))?;
        *group.config.lr() = lr;
        Ok(())
    }

    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let loss = if let Some(loss_fn) = loss_fn {
            self.zero_grad();
            Some(with_grad(|| -> Result<_> {
                let loss = loss_fn()?;
                loss.f_backward()?;
                Ok(loss.f_detach()?)
            })?)
        } else {
            None
        };
        self.update()?;
        Ok(loss)
    }

    fn state_dict(&self) -> Result<Self::State> {
        let mut groups = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let params = group
                .params
                .iter()
                .map(|p| {
                    p.state
                        .as_ref()
                        .map(|state| copy_state(state, None))
                        .transpose()
                })
                .collect::<Result<_>>()?;
            groups.push(AdaptiveGroupState {
                config: group.config,
                params,
            });
        }
        Ok(AdaptiveState { groups })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            self.groups.len() == state.groups.len(),
            "optimizer group count mismatch"
        );
        let mut restored = Vec::new();
        for (group, saved) in self.groups.iter().zip(&state.groups) {
            saved.config.validate()?;
            ensure!(
                group.params.len() == saved.params.len(),
                "optimizer parameter count mismatch"
            );
            let mut params = Vec::new();
            for (param, state) in group.params.iter().zip(&saved.params) {
                params.push(
                    state
                        .as_ref()
                        .map(|state| {
                            let value = real_view(&param.tensor)?;
                            let expected = saved.config.init(&value)?;
                            ensure!(
                                (C::EAGER_STATE || state.step > 0)
                                    && state.buffers.len() == expected.len(),
                                "invalid optimizer state"
                            );
                            for (buffer, expected) in state.buffers.iter().zip(expected) {
                                ensure!(
                                    buffer.defined()
                                        && !buffer.is_sparse()
                                        && buffer.size() == expected.size()
                                        && buffer.f_kind()? == expected.f_kind()?,
                                    "invalid optimizer buffer"
                                );
                            }
                            copy_state(state, Some(value.device()))
                        })
                        .transpose()?,
                );
            }
            restored.push(params);
        }
        for ((group, saved), params) in self.groups.iter_mut().zip(&state.groups).zip(restored) {
            group.config = saved.config;
            for (param, state) in group.params.iter_mut().zip(params) {
                param.state = state;
            }
        }
        Ok(())
    }
}

fn copy_state(state: &ParameterState, device: Option<tch::Device>) -> Result<ParameterState> {
    let buffers = state
        .buffers
        .iter()
        .map(|buffer| {
            let copy = buffer.f_detach_copy()?;
            Ok(copy.f_to_device(device.unwrap_or_else(|| copy.device()))?)
        })
        .collect::<Result<_>>()?;
    Ok(ParameterState {
        step: state.step,
        buffers,
        scalars: state.scalars,
    })
}

pub(super) fn nonnegative(options: &[(&str, f64)]) -> Result<()> {
    for &(name, value) in options {
        ensure!(
            value.is_finite() && value >= 0.0,
            "{name} must be finite and non-negative"
        );
    }
    Ok(())
}

pub(super) fn betas((a, b): (f64, f64)) -> Result<()> {
    ensure!(
        (0.0..1.0).contains(&a) && (0.0..1.0).contains(&b),
        "betas must be in [0, 1)"
    );
    Ok(())
}

pub(super) fn zeros(p: &Tensor, count: usize) -> Result<Vec<Tensor>> {
    (0..count).map(|_| Ok(p.f_zeros_like()?)).collect()
}

pub(super) fn gradient(p: &Tensor, g: &Tensor, maximize: bool, decay: f64) -> Result<Tensor> {
    let g = if maximize {
        g.f_neg()?
    } else {
        g.shallow_clone()
    };
    if decay == 0.0 {
        Ok(g)
    } else {
        Ok(g.f_add(&p.f_mul_scalar(decay)?)?)
    }
}

pub(super) fn moving_square(previous: &Tensor, g: &Tensor, decay: f64) -> Result<Tensor> {
    Ok(previous
        .f_mul_scalar(decay)?
        .f_add(&g.f_square()?.f_mul_scalar(1.0 - decay)?)?)
}

pub(super) fn sparse_values(mask: &Tensor, values: &Tensor) -> Result<Tensor> {
    Ok(Tensor::f_sparse_coo_tensor_indices_size(
        &mask.f_indices()?,
        values,
        mask.size().as_slice(),
        (values.f_kind()?, values.device()),
        true,
    )?)
}

macro_rules! config {
    ($name:ident, $optimizer:ident, $state:ident, { $($field:ident: $ty:ty = $value:expr),+ $(,)? }) => {
        #[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
        pub struct $name { $(pub $field: $ty),+ }

        impl Default for $name {
            fn default() -> Self {
                Self { $($field: $value),+ }
            }
        }

        pub type $optimizer = super::adaptive::AdaptiveOptimizer<$name>;
        pub type $state = super::adaptive::AdaptiveState<$name>;
    };
}
pub(super) use config;

pub(super) fn decay(
    p: &Tensor,
    g: &Tensor,
    maximize: bool,
    lr: f64,
    weight_decay: f64,
    decoupled: bool,
) -> Result<(Tensor, Tensor)> {
    if decoupled {
        Ok((
            p.f_mul_scalar(1.0 - lr * weight_decay)?,
            gradient(p, g, maximize, 0.0)?,
        ))
    } else {
        Ok((p.shallow_clone(), gradient(p, g, maximize, weight_decay)?))
    }
}
