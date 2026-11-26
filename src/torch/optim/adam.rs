//! Adam and AdamW for dense floating-point gradients.

use std::collections::HashSet;

use anyhow::{Context, Result, ensure};
use tch::{Tensor, nn, no_grad};

use super::{Optimizer, var_store_groups};

pub type Adam = AdamOptimizer<false>;
pub type AdamConfig = AdamOptions<false>;
pub type AdamState = AdamStateDict<false>;

pub type AdamW = AdamOptimizer<true>;
pub type AdamWConfig = AdamOptions<true>;
pub type AdamWState = AdamStateDict<true>;

/// Hyperparameters for one group. AdamW defaults to decoupled decay of 0.01.
#[derive(Clone, Copy, Debug)]
pub struct AdamOptions<const DECOUPLED: bool> {
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub amsgrad: bool,
    pub maximize: bool,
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
            for ((param, config), gradient) in self
                .groups
                .iter_mut()
                .flat_map(|group| group.params.iter_mut().map(|param| (param, group.config)))
                .zip(gradients)
            {
                if let Some(gradient) = gradient {
                    param.update(gradient, config)?;
                }
            }
            Ok(())
        })
    }
}

impl Parameter {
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
                None => Some(exp_avg_sq.shallow_clone()),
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

    fn scalar(value: f64) -> Result<Tensor> {
        Ok(Tensor::f_full([], value, (Kind::Double, Device::Cpu))?.set_requires_grad(true))
    }

    fn check_reference<const DECOUPLED: bool>(expected: [f64; 3], moments: [f64; 3]) -> Result<()> {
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
        let loss = restored.step(Some(&mut || Ok(restored_param.f_mul_scalar(0.25)?)))?;
        assert!(!loss.unwrap().requires_grad());
        optimizer.backward_step(&param.f_mul_scalar(0.25)?)?;
        assert!(param.f_equal(&restored_param)?);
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

    #[test]
    fn adam_matches_pytorch_and_resumes() -> Result<()> {
        check_reference::<false>(
            [2.099616858237548, 2.112443752110323, 2.1130268790327027],
            [
                -0.008774781877090326,
                1.1167366565749142,
                1.6900000000000002,
            ],
        )
    }

    #[test]
    fn adamw_matches_pytorch_and_resumes() -> Result<()> {
        assert_eq!(AdamWConfig::default().weight_decay, 0.01);
        check_reference::<true>(
            [2.0596677740863787, 2.0477425948680557, 2.0284023311918338],
            [-0.375, 1.328125, 2.25],
        )
    }
}
