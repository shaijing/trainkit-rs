use anyhow::{Result, ensure};
use tch::{Kind, Tensor, nn, no_grad_guard};

/// Options for sharpness-aware minimization (SAM).
#[derive(Debug, Clone, Copy)]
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
pub struct Sam {
    base_optimizer: nn::Optimizer,
    config: SamConfig,
}

impl Sam {
    pub fn new(base_optimizer: nn::Optimizer, config: SamConfig) -> Result<Self> {
        ensure!(
            config.rho.is_finite() && config.rho >= 0.0,
            "SAM rho must be finite and non-negative"
        );
        ensure!(
            config.perturb_eps.is_finite() && config.perturb_eps >= 0.0,
            "SAM perturbation epsilon must be finite and non-negative"
        );
        Ok(Self {
            base_optimizer,
            config,
        })
    }

    /// Gives schedulers access to the base optimizer and its parameter groups.
    pub fn base_optimizer_mut(&mut self) -> &mut nn::Optimizer {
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

        self.base_optimizer.step();
        Ok(loss)
    }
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
