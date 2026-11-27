//! Adam and AdamW for dense floating-point gradients.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{Context, Result, ensure};
use tch::{Tensor, nn, no_grad};

use super::super::foreach;
use super::checkpoint::{CheckpointState, next_tensor};
use super::{Optimizer, foreach_enabled, fused, validate_new_params, var_store_groups};

pub type Adam = AdamOptimizer<false>;
pub type AdamConfig = AdamOptions<false>;
pub type AdamState = AdamStateDict<false>;

pub type AdamW = AdamOptimizer<true>;
pub type AdamWConfig = AdamOptions<true>;
pub type AdamWState = AdamStateDict<true>;

/// Hyperparameters for one group. AdamW defaults to decoupled decay of 0.01.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AdamOptions<const DECOUPLED: bool> {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
    /// `Some(true)` enables foreach, `Some(false)` disables it, and `None` selects it on CUDA.
    pub foreach: Option<bool>,
    /// Use ATen fused updates where supported, with the normal foreach setting as fallback.
    #[serde(default)]
    pub fused: bool,
}

impl<const DECOUPLED: bool> Default for AdamOptions<DECOUPLED> {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: if DECOUPLED { 0.01 } else { 0.0 },
            amsgrad: false,
            maximize: false,
            foreach: None,
            fused: false,
        }
    }
}

impl<const DECOUPLED: bool> AdamOptions<DECOUPLED> {
    fn validate(self) -> Result<()> {
        for (name, value) in [
            ("learning rate", self.lr),
            ("epsilon", self.eps),
            ("weight decay", self.weight_decay),
        ] {
            ensure!(
                value.is_finite() && value >= 0.0,
                "Adam {name} must be finite and non-negative"
            );
        }
        let (beta1, beta2) = self.betas;
        ensure!(
            (0.0..1.0).contains(&beta1) && (0.0..1.0).contains(&beta2),
            "Adam betas must be in [0, 1)"
        );
        Ok(())
    }
}

/// Per-parameter state, initialized when that parameter first receives a gradient.
#[derive(Debug)]
pub struct AdamParameterState {
    pub step: u64,
    pub exp_avg: Tensor,
    pub exp_avg_sq: Tensor,
    pub max_exp_avg_sq: Option<Tensor>,
}

#[derive(Debug)]
pub struct AdamGroupState<const DECOUPLED: bool> {
    pub config: AdamOptions<DECOUPLED>,
    pub params: Vec<Option<AdamParameterState>>,
}

/// Restore with the same group and parameter ordering. Save weights separately.
#[derive(Debug)]
pub struct AdamStateDict<const DECOUPLED: bool> {
    pub groups: Vec<AdamGroupState<DECOUPLED>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct AdamGroupMetadata<const DECOUPLED: bool> {
    config: AdamOptions<DECOUPLED>,
    steps: Vec<Option<u64>>,
}

impl<const DECOUPLED: bool> CheckpointState for AdamStateDict<DECOUPLED> {
    type Metadata = Vec<AdamGroupMetadata<DECOUPLED>>;

    fn kind() -> String {
        if DECOUPLED {
            "adamw".into()
        } else {
            "adam".into()
        }
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        self.groups
            .into_iter()
            .map(|group| {
                let steps = group
                    .params
                    .into_iter()
                    .map(|param| {
                        param.map(|param| {
                            tensors.push(param.exp_avg);
                            tensors.push(param.exp_avg_sq);
                            tensors.extend(param.max_exp_avg_sq);
                            param.step
                        })
                    })
                    .collect();
                AdamGroupMetadata {
                    config: group.config,
                    steps,
                }
            })
            .collect()
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        let groups = metadata
            .into_iter()
            .map(|group| {
                let params = group
                    .steps
                    .into_iter()
                    .map(|step| {
                        step.map(|step| {
                            Ok(AdamParameterState {
                                step,
                                exp_avg: next_tensor(tensors)?,
                                exp_avg_sq: next_tensor(tensors)?,
                                max_exp_avg_sq: group
                                    .config
                                    .amsgrad
                                    .then(|| next_tensor(tensors))
                                    .transpose()?,
                            })
                        })
                        .transpose()
                    })
                    .collect::<Result<_>>()?;
                Ok(AdamGroupState {
                    config: group.config,
                    params,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { groups })
    }
}

struct Parameter {
    tensor: Tensor,
    state: Option<AdamParameterState>,
}

struct Group<const DECOUPLED: bool> {
    config: AdamOptions<DECOUPLED>,
    params: Vec<Parameter>,
}

/// Shared implementation behind the [Adam] and [AdamW] types.
pub struct AdamOptimizer<const DECOUPLED: bool> {
    groups: Vec<Group<DECOUPLED>>,
}

impl<const DECOUPLED: bool> AdamOptimizer<DECOUPLED> {
    pub fn new(
        params: impl IntoIterator<Item = Tensor>,
        config: AdamOptions<DECOUPLED>,
    ) -> Result<Self> {
        Self::with_groups([(params.into_iter().collect(), config)])
    }

    /// Uses the VarStore's group indices and parameter registration order.
    pub fn build(vars: &nn::VarStore, config: AdamOptions<DECOUPLED>) -> Result<Self> {
        Self::with_groups(var_store_groups(vars, config)?)
    }

    /// Group indices and checkpoint order follow the iterator order.
    pub fn with_groups(
        groups: impl IntoIterator<Item = (Vec<Tensor>, AdamOptions<DECOUPLED>)>,
    ) -> Result<Self> {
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
                    "Adam requires dense floating-point trainable leaf tensors"
                );
                ensure!(
                    tensor.numel() == 0 || seen.insert((tensor.device(), tensor.data_ptr())),
                    "duplicate Adam parameter"
                );
                params.push(Parameter {
                    tensor,
                    state: None,
                });
            }
            selected.push(Group { config, params });
        }
        ensure!(
            selected.iter().any(|group| !group.params.is_empty()),
            "Adam requires at least one parameter"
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
            let mut gradients = Vec::new();
            for group in &self.groups {
                for param in &group.params {
                    let grad = param.tensor.grad();
                    let active = param.tensor.requires_grad() && grad.defined();
                    if active {
                        ensure!(!grad.is_sparse(), "Adam requires dense gradients");
                        ensure!(
                            param
                                .state
                                .as_ref()
                                .is_none_or(|state| state.step < u64::MAX),
                            "Adam step counter overflow"
                        );
                    }
                    gradients.push(active.then_some(grad));
                }
            }
            let mut gradients = gradients.into_iter();
            for group in &mut self.groups {
                let mut batches = HashMap::<_, Vec<_>>::new();
                let mut fused_batches = HashMap::<_, Vec<_>>::new();
                for (param, gradient) in group.params.iter_mut().zip(gradients.by_ref()) {
                    if let Some(gradient) = gradient {
                        let device = param.tensor.device();
                        if group.config.fused && param.fused_eligible(&gradient) {
                            fused_batches
                                .entry((device, param.tensor.kind()))
                                .or_default()
                                .push((param, gradient));
                        } else if foreach_enabled(group.config.foreach, device) {
                            batches
                                .entry((device, param.tensor.kind()))
                                .or_default()
                                .push((param, gradient));
                        } else {
                            param.update(gradient, group.config)?;
                        }
                    }
                }
                for batch in fused_batches.into_values() {
                    update_fused(batch, group.config)?;
                }
                for batch in batches.into_values() {
                    update_foreach(batch, group.config)?;
                }
            }
            Ok(())
        })
    }
}

fn update_fused<const DECOUPLED: bool>(
    batch: Vec<(&mut Parameter, Tensor)>,
    config: AdamOptions<DECOUPLED>,
) -> Result<()> {
    let (parameters, grads): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
    let count = parameters.len();
    let mut tensors = Vec::with_capacity(count);
    let mut states = Vec::with_capacity(count);
    let mut means = Vec::with_capacity(count);
    let mut variances = Vec::with_capacity(count);
    let mut maxima = Vec::new();

    for param in &parameters {
        let state = match &param.state {
            Some(state) => AdamParameterState {
                step: state.step + 1,
                exp_avg: state.exp_avg.shallow_clone(),
                exp_avg_sq: state.exp_avg_sq.shallow_clone(),
                max_exp_avg_sq: state.max_exp_avg_sq.as_ref().map(Tensor::shallow_clone),
            },
            None => AdamParameterState {
                step: 1,
                exp_avg: param.tensor.f_zeros_like()?,
                exp_avg_sq: param.tensor.f_zeros_like()?,
                max_exp_avg_sq: config
                    .amsgrad
                    .then(|| param.tensor.f_zeros_like())
                    .transpose()?,
            },
        };
        tensors.push(param.tensor.shallow_clone());
        means.push(state.exp_avg.shallow_clone());
        variances.push(state.exp_avg_sq.shallow_clone());
        maxima.extend(state.max_exp_avg_sq.as_ref().map(Tensor::shallow_clone));
        states.push(state);
    }

    // ATen reads the incremented step for bias correction. Keep exact u64
    // counters in optimizer state and transfer the batch of FP32 inputs once.
    let steps: Vec<_> = states.iter().map(|state| state.step as f32).collect();
    let steps = Tensor::f_from_slice(&steps)?
        .f_to_device(tensors[0].device())?
        .f_unbind(0)?;
    fused::adam(
        &tensors, &grads, &means, &variances, &maxima, &steps, config,
    )?;
    for (param, state) in parameters.into_iter().zip(states) {
        param.state = Some(state);
    }
    Ok(())
}

fn update_foreach<const DECOUPLED: bool>(
    batch: Vec<(&mut Parameter, Tensor)>,
    config: AdamOptions<DECOUPLED>,
) -> Result<()> {
    let (parameters, mut grads): (Vec<_>, Vec<_>) = batch.into_iter().unzip();
    let count = parameters.len();
    let mut tensors = Vec::with_capacity(count);
    let mut means = Vec::with_capacity(count);
    let mut variances = Vec::with_capacity(count);
    let mut maxima = Vec::new();
    let mut steps = Vec::with_capacity(count);
    let mut step_sizes = Vec::with_capacity(count);
    let mut corrections = Vec::with_capacity(count);
    let (beta1, beta2) = config.betas;

    for param in &parameters {
        tensors.push(param.tensor.shallow_clone());
        let step = if let Some(state) = &param.state {
            means.push(state.exp_avg.shallow_clone());
            variances.push(state.exp_avg_sq.shallow_clone());
            if let Some(maximum) = &state.max_exp_avg_sq {
                maxima.push(maximum.shallow_clone());
            }
            state.step + 1
        } else {
            means.push(param.tensor.f_zeros_like()?);
            variances.push(param.tensor.f_zeros_like()?);
            if config.amsgrad {
                maxima.push(param.tensor.f_zeros_like()?);
            }
            1
        };
        steps.push(step);
        step_sizes.push(-config.lr / (1.0 - beta1.powf(step as f64)));
        corrections.push((1.0 - beta2.powf(step as f64)).sqrt());
    }

    if config.maximize {
        grads = foreach::neg(&grads)?;
    }
    if config.weight_decay != 0.0 {
        if DECOUPLED {
            foreach::mul_scalar_(&mut tensors, 1.0 - config.lr * config.weight_decay)?;
        } else {
            grads = foreach::add(&grads, &tensors, config.weight_decay)?;
        }
    }
    foreach::lerp_scalar_(&mut means, &grads, 1.0 - beta1)?;
    foreach::mul_scalar_(&mut variances, beta2)?;
    foreach::addcmul_(&mut variances, &grads, &grads, 1.0 - beta2)?;
    let mut denom = if config.amsgrad {
        foreach::maximum_(&mut maxima, &variances)?;
        foreach::sqrt(&maxima)?
    } else {
        foreach::sqrt(&variances)?
    };
    foreach::div_scalars_(&mut denom, &corrections)?;
    foreach::add_scalar_(&mut denom, config.eps)?;
    foreach::addcdiv_scalars_(&mut tensors, &means, &denom, &step_sizes)?;

    let mut maxima = maxima.into_iter();
    for (((param, step), exp_avg), exp_avg_sq) in
        parameters.into_iter().zip(steps).zip(means).zip(variances)
    {
        param.state = Some(AdamParameterState {
            step,
            exp_avg,
            exp_avg_sq,
            max_exp_avg_sq: maxima.next(),
        });
    }
    Ok(())
}

impl Parameter {
    fn fused_eligible(&self, grad: &Tensor) -> bool {
        fused::eligible(&self.tensor, grad)
            && self.state.as_ref().is_none_or(|state| {
                // Every integer up to 2^24 fits in the kernel's FP32 step scalar.
                state.step < (1 << 24)
                    && state.exp_avg.is_contiguous()
                    && state.exp_avg_sq.is_contiguous()
                    && state
                        .max_exp_avg_sq
                        .as_ref()
                        .is_none_or(Tensor::is_contiguous)
            })
    }

    fn update<const DECOUPLED: bool>(
        &mut self,
        mut grad: Tensor,
        config: AdamOptions<DECOUPLED>,
    ) -> Result<()> {
        if config.maximize {
            grad = grad.f_neg()?;
        }
        if !DECOUPLED && config.weight_decay != 0.0 {
            grad = grad.f_add(&self.tensor.f_mul_scalar(config.weight_decay)?)?;
        }
        let (beta1, beta2) = config.betas;
        let squared = grad.f_square()?.f_mul_scalar(1.0 - beta2)?;
        let (step, exp_avg, exp_avg_sq) = match &self.state {
            Some(state) => (
                state.step + 1,
                state.exp_avg.f_lerp(&grad, 1.0 - beta1)?,
                state.exp_avg_sq.f_mul_scalar(beta2)?.f_add(&squared)?,
            ),
            None => (1, grad.f_zeros_like()?.f_lerp(&grad, 1.0 - beta1)?, squared),
        };
        let max_exp_avg_sq = if config.amsgrad {
            match self
                .state
                .as_ref()
                .and_then(|state| state.max_exp_avg_sq.as_ref())
            {
                Some(maximum) => Some(maximum.f_maximum(&exp_avg_sq)?),
                None => Some(exp_avg_sq.f_detach_copy()?),
            }
        } else {
            None
        };
        let correction1 = 1.0 - beta1.powf(step as f64);
        let correction2 = 1.0 - beta2.powf(step as f64);
        let denom = max_exp_avg_sq
            .as_ref()
            .unwrap_or(&exp_avg_sq)
            .f_sqrt()?
            .f_div_scalar(correction2.sqrt())?
            .f_add_scalar(config.eps)?;
        let delta = exp_avg
            .f_div(&denom)?
            .f_mul_scalar(-config.lr / correction1)?;
        let updated = if DECOUPLED && config.weight_decay != 0.0 {
            self.tensor
                .f_mul_scalar(1.0 - config.lr * config.weight_decay)?
                .f_add(&delta)?
        } else {
            self.tensor.f_add(&delta)?
        };
        self.tensor.f_copy_(&updated)?;
        self.state = Some(AdamParameterState {
            step,
            exp_avg,
            exp_avg_sq,
            max_exp_avg_sq,
        });
        Ok(())
    }
}

impl AdamParameterState {
    fn copy_to(&self, param: &Tensor, amsgrad: bool) -> Result<Self> {
        ensure!(
            self.step > 0,
            "Adam step must be positive for initialized state"
        );
        ensure!(
            self.max_exp_avg_sq.is_some() == amsgrad,
            "Adam AMSGrad state does not match group configuration"
        );
        let copy = |tensor: &Tensor| -> Result<Tensor> {
            ensure!(
                tensor.defined()
                    && !tensor.is_sparse()
                    && tensor.size() == param.size()
                    && tensor.kind() == param.kind(),
                "invalid Adam moment tensor"
            );
            Ok(tensor
                .f_detach()?
                .f_detach_copy()?
                .f_to_device(param.device())?)
        };
        Ok(Self {
            step: self.step,
            exp_avg: copy(&self.exp_avg)?,
            exp_avg_sq: copy(&self.exp_avg_sq)?,
            max_exp_avg_sq: self.max_exp_avg_sq.as_ref().map(copy).transpose()?,
        })
    }
}

impl<const DECOUPLED: bool> Optimizer for AdamOptimizer<DECOUPLED> {
    type State = AdamStateDict<DECOUPLED>;
    type GroupConfig = AdamOptions<DECOUPLED>;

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
            "Adam learning rate must be finite and non-negative"
        );
        let group = self
            .groups
            .get_mut(group)
            .with_context(|| format!("unknown Adam parameter group {group}"))?;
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
                let params = group
                    .params
                    .iter()
                    .map(|param| {
                        param
                            .state
                            .as_ref()
                            .map(|state| state.copy_to(&param.tensor, group.config.amsgrad))
                            .transpose()
                    })
                    .collect::<Result<_>>()?;
                Ok(AdamGroupState {
                    config: group.config,
                    params,
                })
            })
            .collect::<Result<_>>()?;
        Ok(AdamStateDict { groups })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            self.groups.len() == state.groups.len(),
            "Adam parameter group count mismatch"
        );
        let restored = self
            .groups
            .iter()
            .zip(&state.groups)
            .enumerate()
            .map(|(index, (group, saved))| {
                saved.config.validate()?;
                ensure!(
                    group.params.len() == saved.params.len(),
                    "Adam parameter count mismatch in group {index}"
                );
                group
                    .params
                    .iter()
                    .zip(&saved.params)
                    .enumerate()
                    .map(|(index, (param, state))| {
                        state
                            .as_ref()
                            .map(|state| state.copy_to(&param.tensor, saved.config.amsgrad))
                            .transpose()
                            .with_context(|| format!("restoring Adam parameter {index}"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        for ((group, saved), params) in self.groups.iter_mut().zip(&state.groups).zip(restored) {
            group.config = saved.config;
            for (param, state) in group.params.iter_mut().zip(params) {
                param.state = state;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    fn check_reference<const DECOUPLED: bool>(
        expected: [f64; 3],
        moments: [f64; 3],
        foreach: bool,
        fused: bool,
        device: Device,
    ) -> Result<()> {
        let scalar = |value| -> Result<Tensor> {
            Ok(Tensor::f_full([], value, (Kind::Double, device))?.set_requires_grad(true))
        };
        let param = scalar(2.0)?;
        let unused = scalar(3.0)?;
        let mut optimizer = AdamOptimizer::new(
            [param.shallow_clone(), unused],
            AdamOptions::<DECOUPLED> {
                lr: 0.1,
                betas: (0.5, 0.75),
                eps: 0.01,
                weight_decay: 0.2,
                amsgrad: true,
                maximize: true,
                foreach: Some(foreach),
                fused,
            },
        )?;
        for (gradient, expected) in [3.0, -0.5].into_iter().zip(expected) {
            optimizer.backward_step(&param.f_mul_scalar(gradient)?)?;
            assert!((param.f_double_value(&[])? - expected).abs() < 1e-12);
        }

        let restored_param = scalar(param.f_double_value(&[])?)?;
        let mut restored = AdamOptimizer::new(
            [restored_param.shallow_clone(), scalar(3.0)?],
            AdamOptions::<DECOUPLED>::default(),
        )?;
        restored.load_state_dict(&optimizer.state_dict()?)?;
        assert_eq!(
            restored.state_dict()?.groups[0].config.foreach,
            Some(foreach)
        );
        assert_eq!(restored.state_dict()?.groups[0].config.fused, fused);
        restored.set_fused(false);
        restored.set_foreach(Some(!foreach));
        let loss = restored.step(Some(&mut || Ok(restored_param.f_mul_scalar(0.25)?)))?;
        assert!(!loss.unwrap().requires_grad());
        optimizer.backward_step(&param.f_mul_scalar(0.25)?)?;
        assert!((param.f_double_value(&[])? - restored_param.f_double_value(&[])?).abs() < 1e-12);
        assert!((restored_param.f_double_value(&[])? - expected[2]).abs() < 1e-12);

        let state = restored.state_dict()?;
        assert!(state.groups[0].params[1].is_none());
        let state = state.groups[0].params[0].as_ref().unwrap();
        assert_eq!(state.step, 3);
        for (tensor, expected) in [
            &state.exp_avg,
            &state.exp_avg_sq,
            state.max_exp_avg_sq.as_ref().unwrap(),
        ]
        .into_iter()
        .zip(moments)
        {
            assert!((tensor.f_double_value(&[])? - expected).abs() < 1e-12);
        }
        Ok(())
    }

    fn reference_modes() -> impl Iterator<Item = (bool, bool, Device)> {
        [
            (false, false, Device::Cpu),
            (true, false, Device::Cpu),
            (false, true, Device::Cpu),
        ]
        .into_iter()
        .chain(tch::Cuda::is_available().then_some((false, true, Device::Cuda(0))))
    }

    #[test]
    fn adam_matches_pytorch_and_resumes() -> Result<()> {
        for (foreach, fused, device) in reference_modes() {
            check_reference::<false>(
                [2.099616858237548, 2.112443752110323, 2.1130268790327027],
                [
                    -0.008774781877090326,
                    1.1167366565749142,
                    1.6900000000000002,
                ],
                foreach,
                fused,
                device,
            )?;
        }
        Ok(())
    }

    #[test]
    fn adamw_matches_pytorch_and_resumes() -> Result<()> {
        assert_eq!(AdamWConfig::default().weight_decay, 0.01);
        for (foreach, fused, device) in reference_modes() {
            check_reference::<true>(
                [2.0596677740863787, 2.0477425948680557, 2.0284023311918338],
                [-0.375, 1.328125, 2.25],
                foreach,
                fused,
                device,
            )?;
        }
        Ok(())
    }

    #[test]
    fn batched_adam_uses_each_parameters_step_for_bias_correction() -> Result<()> {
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
        let config = AdamConfig {
            foreach: (device == Device::Cpu).then_some(true),
            fused,
            ..Default::default()
        };
        let mut optimizer = Adam::new([first.shallow_clone(), second.shallow_clone()], config)?;
        optimizer.backward_step(&first.f_mul_scalar(3.0)?)?;

        let first_reference = scalar(first.f_double_value(&[])?)?;
        let second_reference = scalar(3.0)?;
        let mut reference = Adam::new(
            [
                first_reference.shallow_clone(),
                second_reference.shallow_clone(),
            ],
            config,
        )?;
        reference.load_state_dict(&optimizer.state_dict()?)?;
        reference.set_foreach(Some(false));
        reference.set_fused(false);
        for (optimizer, first, second) in [
            (&mut optimizer, &first, &second),
            (&mut reference, &first_reference, &second_reference),
        ] {
            optimizer.backward_step(
                &first
                    .f_mul_scalar(-0.5)?
                    .f_add(&second.f_mul_scalar(2.0)?)?,
            )?;
        }
        let state = optimizer.state_dict()?;
        assert_eq!(state.groups[0].params[0].as_ref().unwrap().step, 2);
        assert_eq!(state.groups[0].params[1].as_ref().unwrap().step, 1);
        assert!((first.f_double_value(&[])? - first_reference.f_double_value(&[])?).abs() < 1e-12);
        assert!(
            (second.f_double_value(&[])? - second_reference.f_double_value(&[])?).abs() < 1e-12
        );
        Ok(())
    }
}
