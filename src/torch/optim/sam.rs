use std::collections::VecDeque;

use anyhow::{Context, Result, ensure};
use tch::{Kind, Tensor, nn, no_grad_guard};

use super::Optimizer;
use super::checkpoint::CheckpointState;

/// Options for sharpness-aware minimization (SAM).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct SamConfig {
    pub rho: f64,
    pub adaptive: bool,
    pub use_gc: bool,
    pub perturb_eps: f64,
}

impl Default for SamConfig {
    fn default() -> Self {
        Self {
            rho: 0.05,
            adaptive: false,
            use_gc: false,
            perturb_eps: 1e-12,
        }
    }
}

/// SAM uses two forward/backward passes and delegates the final update to a
/// tch optimizer such as SGD or AdamW.
pub struct Sam<O = nn::Optimizer> {
    base_optimizer: O,
    config: SamConfig,
}

/// SAM configuration and the base optimizer's state at a step boundary.
#[derive(Debug)]
pub struct SamState<S> {
    pub config: SamConfig,
    pub base_optimizer: S,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct SamMetadata<M> {
    config: SamConfig,
    base_optimizer: M,
}

impl<S: CheckpointState> CheckpointState for SamState<S> {
    type Metadata = SamMetadata<S::Metadata>;

    fn kind() -> String {
        format!("sam({})", S::kind())
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        SamMetadata {
            config: self.config,
            base_optimizer: self.base_optimizer.into_parts(tensors),
        }
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        Ok(Self {
            config: metadata.config,
            base_optimizer: S::from_parts(metadata.base_optimizer, tensors)?,
        })
    }
}

impl<O: Optimizer> Sam<O> {
    pub fn new(base_optimizer: O, config: SamConfig) -> Result<Self> {
        validate_config(config)?;
        Ok(Self {
            base_optimizer,
            config,
        })
    }

    /// Gives schedulers access to the base optimizer and its parameter groups.
    pub fn base_optimizer_mut(&mut self) -> &mut O {
        &mut self.base_optimizer
    }

    /// Runs the loss closure twice on the same batch and returns the detached
    /// loss from the unperturbed pass. The closure computes the forward pass;
    /// SAM runs backward and clears gradients before each pass.
    ///
    /// The closure also controls side effects such as BatchNorm running stats.
    pub fn step(&mut self, mut loss_fn: impl FnMut() -> Result<Tensor>) -> Result<Tensor> {
        self.base_optimizer.zero_grad();
        let loss = loss_fn()?;
        loss.f_backward()?;
        let loss = loss.f_detach()?;

        let mut perturbation = Perturbation::default();
        let second_pass = (|| -> Result<()> {
            perturbation.apply(self.base_optimizer.trainable_variables(), self.config)?;
            self.base_optimizer.zero_grad();
            loss_fn()?.f_backward()?;
            Ok(())
        })();
        let restore = perturbation.restore();
        if second_pass.is_err() {
            self.base_optimizer.zero_grad();
        }
        restore?;
        second_pass?;

        self.base_optimizer.step(None)?;
        Ok(loss)
    }
}

impl<O: Optimizer> Optimizer for Sam<O> {
    type State = SamState<O::State>;
    type GroupConfig = O::GroupConfig;

    fn add_param_group(&mut self, params: Vec<Tensor>, config: Self::GroupConfig) -> Result<usize> {
        self.base_optimizer.add_param_group(params, config)
    }

    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        self.base_optimizer.set_lr_group(group, lr)
    }

    fn zero_grad(&mut self) {
        self.base_optimizer.zero_grad();
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        self.base_optimizer.trainable_variables()
    }

    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let loss_fn = loss_fn.context("SAM requires a loss closure")?;
        Sam::step(self, loss_fn).map(Some)
    }

    fn state_dict(&self) -> Result<Self::State> {
        Ok(SamState {
            config: self.config,
            base_optimizer: self.base_optimizer.state_dict()?,
        })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        validate_config(state.config)?;
        self.base_optimizer.load_state_dict(&state.base_optimizer)?;
        self.config = state.config;
        Ok(())
    }
}

fn validate_config(config: SamConfig) -> Result<()> {
    ensure!(
        config.rho.is_finite() && config.rho >= 0.0,
        "SAM rho must be finite and non-negative"
    );
    ensure!(
        config.perturb_eps.is_finite() && config.perturb_eps >= 0.0,
        "SAM perturbation epsilon must be finite and non-negative"
    );
    Ok(())
}

/// Holds exact copies so restoring parameters does not incur rounding error.
#[derive(Default)]
struct Perturbation {
    saved: Vec<(Tensor, Tensor)>,
}

impl Perturbation {
    fn apply(&mut self, params: Vec<Tensor>, config: SamConfig) -> Result<()> {
        let _guard = no_grad_guard();
        let with_grad: Vec<_> = params
            .into_iter()
            .filter_map(|param| {
                let grad = param.grad();
                (param.requires_grad() && grad.defined()).then_some((param, grad))
            })
            .collect();
        let Some((first, _)) = with_grad.first() else {
            return Ok(());
        };
        let norms = with_grad
            .iter()
            .map(|(param, grad)| {
                ensure!(
                    !grad.is_sparse() && grad.is_floating_point(),
                    "SAM requires dense floating-point gradients"
                );
                let norm_grad = match grad.kind() {
                    Kind::Half | Kind::BFloat16 => grad.f_to_kind(Kind::Float)?,
                    _ => grad.shallow_clone(),
                };
                let weighted = if config.adaptive {
                    norm_grad.f_mul(&param.f_abs()?)?
                } else {
                    norm_grad
                };
                Ok(weighted.f_norm()?.f_to_device(first.device())?)
            })
            .collect::<Result<Vec<_>>>()?;
        let denom = Tensor::f_stack(&norms, 0)?
            .f_to_kind(Kind::Float)?
            .f_square()?
            .f_sum(Kind::Float)?
            .f_sqrt()?
            .f_add_scalar(config.perturb_eps)?;
        let norm = denom.f_double_value(&[])?;
        ensure!(norm.is_finite(), "SAM gradient norm is not finite");
        if norm == 0.0 || config.rho == 0.0 {
            return Ok(());
        }

        let scale = denom.f_reciprocal()?.f_mul_scalar(config.rho)?;
        for (mut param, grad) in with_grad {
            // The Python implementation computes the norm before centralizing gradients.
            let grad = if config.use_gc && grad.dim() > 1 {
                let dims: Vec<_> = (1..grad.dim() as i64).collect();
                grad.f_sub(&grad.f_mean_dim(dims.as_slice(), true, grad.kind())?)?
            } else {
                grad
            };
            let direction = if config.adaptive {
                param.f_square()?.f_mul(&grad)?
            } else {
                grad
            };
            let delta =
                direction.f_mul(&scale.f_to_device(param.device())?.f_to_kind(param.kind())?)?;
            let original = param.f_detach_copy()?;
            self.saved.push((param.shallow_clone(), original));
            let _ = param.f_add_(&delta)?;
        }
        Ok(())
    }

    fn restore(&mut self) -> Result<()> {
        let _guard = no_grad_guard();
        while let Some((param, original)) = self.saved.last_mut() {
            param.f_copy_(original)?;
            self.saved.pop();
        }
        Ok(())
    }
}

impl Drop for Perturbation {
    fn drop(&mut self) {
        // A user-supplied closure can panic after the parameters were perturbed.
        let _guard = no_grad_guard();
        for (param, original) in &mut self.saved {
            let _ = param.f_copy_(original);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torch::optim::muon::{Muon, MuonConfig};
    use tch::Device;

    #[test]
    fn sam_with_muon_resumes_the_next_update() -> Result<()> {
        let weights = Tensor::f_ones([2, 3], (Kind::Float, Device::Cpu))?.set_requires_grad(true);
        let mut optimizer = Sam::new(
            Muon::new([weights.shallow_clone()], MuonConfig::default())?,
            SamConfig {
                rho: 0.1,
                ..Default::default()
            },
        )?;
        let loss = |weights: &Tensor| Ok(weights.f_square()?.f_sum(Kind::Float)?);
        assert!(Optimizer::step(&mut optimizer, None).is_err());
        let detached_loss = Optimizer::step(&mut optimizer, Some(&mut || loss(&weights)))?
            .expect("SAM returns the first loss");
        assert!(!detached_loss.requires_grad());

        let mut state = optimizer.state_dict()?;
        let buffer = state.base_optimizer.momentum_buffers[0].as_ref().unwrap();
        assert!(buffer.f_norm()?.f_double_value(&[])? > 0.0);

        let restored_weights = weights.f_detach_copy()?.f_detach()?.set_requires_grad(true);
        let mut restored = Sam::new(
            Muon::new(
                [restored_weights.shallow_clone()],
                MuonConfig {
                    lr: 0.1,
                    ..Default::default()
                },
            )?,
            SamConfig::default(),
        )?;
        restored.load_state_dict(&state)?;
        assert_eq!(restored.state_dict()?.config.rho, 0.1);

        // A failed import leaves the previously restored state in place.
        state.base_optimizer.momentum_buffers[0] =
            Some(Tensor::f_zeros([3, 2], (Kind::Float, Device::Cpu))?);
        assert!(restored.load_state_dict(&state).is_err());

        let _ = optimizer.step(|| loss(&weights))?;
        let _ = restored.step(|| loss(&restored_weights))?;
        assert!(weights.f_equal(&restored_weights)?);
        Ok(())
    }

    #[test]
    fn sam_with_tch_sgd_can_train_but_cannot_checkpoint() -> Result<()> {
        use tch::nn::OptimizerConfig;

        let vars = nn::VarStore::new(Device::Cpu);
        let weights = vars.root().ones("weights", &[2, 3]);
        let mut optimizer = Sam::new(nn::Sgd::default().build(&vars, 0.1)?, SamConfig::default())?;
        let original = weights.f_detach_copy()?;
        let _ = optimizer.step(|| Ok(weights.f_square()?.f_sum(Kind::Float)?))?;
        assert!(!weights.f_equal(&original)?);
        assert!(optimizer.state_dict().is_err());
        assert!(
            optimizer
                .load_state_dict(&SamState {
                    config: SamConfig::default(),
                    base_optimizer: (),
                })
                .is_err()
        );
        Ok(())
    }
}
