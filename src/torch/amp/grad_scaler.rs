use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use tch::{Device, Kind, Tensor, no_grad_guard};

use super::foreach_non_finite_check_and_unscale_;
use crate::torch::optim::Optimizer;

/// Dynamic loss scaling settings. Defaults match PyTorch GradScaler.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradScalerConfig {
    pub init_scale: f32,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: i32,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65_536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2_000,
        }
    }
}

impl GradScalerConfig {
    fn validate(self) -> Result<()> {
        ensure!(
            self.init_scale.is_finite() && self.init_scale > 0.0,
            "initial scale must be finite and positive"
        );
        ensure!(
            self.growth_factor.is_finite() && self.growth_factor > 1.0,
            "growth factor must be finite and greater than 1"
        );
        ensure!(
            self.backoff_factor > 0.0 && self.backoff_factor < 1.0,
            "backoff factor must be between 0 and 1"
        );
        ensure!(self.growth_interval > 0, "growth interval must be positive");
        Ok(())
    }
}

/// Serializable checkpoint for a scaler between iterations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradScalerState {
    pub config: GradScalerConfig,
    pub scale: f32,
    pub growth_tracker: i32,
}

enum Iteration {
    Ready,
    Scaling,
    Stepped(Tensor),
    Failed,
}

/// Dynamic loss scaling for one optimizer step per iteration with dense CPU or
/// CUDA gradients. The optimizer must support stepping with existing gradients.
///
/// Call `scale(loss)?.f_backward()?`, `step(optimizer)?`, then `update()?`.
/// For accumulation, scale each loss before stepping. For gradient clipping,
/// use `unscale(optimizer)?` and clip before stepping the returned handle.
pub struct GradScaler {
    config: GradScalerConfig,
    scale: Tensor,
    growth_tracker: Tensor,
    iteration: Iteration,
}

impl GradScaler {
    /// Creates the scale and growth tracker on the given CPU or CUDA device.
    pub fn new(device: Device, config: GradScalerConfig) -> Result<Self> {
        validate_device(device)?;
        config.validate()?;
        Ok(Self {
            config,
            scale: Tensor::f_full([], f64::from(config.init_scale), (Kind::Float, device))?,
            growth_tracker: Tensor::f_zeros([], (Kind::Int, device))?,
            iteration: Iteration::Ready,
        })
    }

    /// Multiplies a floating-point loss by the scale while retaining autograd.
    pub fn scale(&mut self, loss: &Tensor) -> Result<Tensor> {
        ensure!(
            matches!(self.iteration, Iteration::Ready | Iteration::Scaling),
            "finish or discard the current GradScaler iteration before scaling another loss"
        );
        let device = loss.device();
        validate_device(device)?;
        ensure!(
            loss.f_is_floating_point()?,
            "GradScaler requires a floating-point loss"
        );
        // Mul treats a 0-D tensor as a scalar in type promotion. Promote low
        // precision losses so the initial FP32 scale also works for FP16.
        let loss = match loss.f_kind()? {
            Kind::Half | Kind::BFloat16 => loss.f_to_kind(Kind::Float)?,
            _ => loss.shallow_clone(),
        };
        let scaled = loss.f_mul(&self.scale.f_to_device(device)?)?;
        self.iteration = Iteration::Scaling;
        Ok(scaled)
    }

    /// Unscales the optimizer's gradients once and checks them for Inf/NaN.
    /// The returned handle keeps the scaler and optimizer paired until step.
    /// Clear gradients and call `discard_iteration` if this operation fails.
    pub fn unscale<'a, O: Optimizer + ?Sized>(
        &'a mut self,
        optimizer: &'a mut O,
    ) -> Result<UnscaledGradients<'a, O>> {
        ensure!(
            matches!(self.iteration, Iteration::Scaling),
            "GradScaler requires a scaled loss before unscaling gradients"
        );
        // Once unscaling starts, an error or abandoned handle must never
        // allow a second unscale of the same gradients.
        self.iteration = Iteration::Failed;
        let found_inf = self.unscale_gradients(optimizer.trainable_variables())?;
        Ok(UnscaledGradients {
            scaler: self,
            optimizer,
            found_inf,
        })
    }

    /// Unscales and steps the optimizer. Returns false when Inf/NaN skips it.
    pub fn step(&mut self, optimizer: &mut (impl Optimizer + ?Sized)) -> Result<bool> {
        self.unscale(optimizer)?.step()
    }

    /// Updates the scale after a completed or skipped optimizer step.
    pub fn update(&mut self) -> Result<()> {
        let Iteration::Stepped(found_inf) = &self.iteration else {
            anyhow::bail!("GradScaler update requires a completed step");
        };
        let _ = self.scale.f_internal_amp_update_scale_(
            &self.growth_tracker,
            found_inf,
            self.config.growth_factor,
            self.config.backoff_factor,
            i64::from(self.config.growth_interval),
        )?;
        self.iteration = Iteration::Ready;
        Ok(())
    }

    /// Resets iteration bookkeeping. Clear the optimizer's gradients before
    /// starting over. Any parameter updates already performed still apply.
    pub fn discard_iteration(&mut self) {
        self.iteration = Iteration::Ready;
    }

    /// Reads the current scale. This synchronizes when the scale is on CUDA.
    pub fn get_scale(&self) -> Result<f32> {
        Ok(self.scale.f_double_value(&[])? as f32)
    }

    pub fn state_dict(&self) -> Result<GradScalerState> {
        self.require_ready()?;
        Ok(GradScalerState {
            config: self.config,
            scale: self.get_scale()?,
            growth_tracker: self.growth_tracker.f_int64_value(&[])? as i32,
        })
    }

    /// Restores scaler configuration and counters on the scaler's device.
    pub fn load_state_dict(&mut self, state: &GradScalerState) -> Result<()> {
        self.require_ready()?;
        state.config.validate()?;
        // ATen permits underflow to zero after repeated backoff.
        ensure!(
            state.scale.is_finite() && state.scale >= 0.0,
            "invalid checkpoint scale"
        );
        ensure!(
            (0..state.config.growth_interval).contains(&state.growth_tracker),
            "invalid checkpoint growth tracker"
        );
        let device = self.scale.device();
        let scale = Tensor::f_full([], f64::from(state.scale), (Kind::Float, device))?;
        let tracker = Tensor::f_full([], i64::from(state.growth_tracker), (Kind::Int, device))?;
        self.config = state.config;
        self.scale = scale;
        self.growth_tracker = tracker;
        Ok(())
    }

    fn require_ready(&self) -> Result<()> {
        ensure!(
            matches!(self.iteration, Iteration::Ready),
            "checkpoint GradScaler between iterations"
        );
        Ok(())
    }

    fn unscale_gradients(&self, parameters: Vec<Tensor>) -> Result<Tensor> {
        let _no_grad = no_grad_guard();
        let mut batches = HashMap::<Device, HashMap<Kind, Vec<Tensor>>>::new();
        for parameter in parameters {
            let grad = parameter.f_grad()?;
            if !grad.defined() {
                continue;
            }
            validate_device(grad.device())?;
            let kind = grad.f_kind()?;
            ensure!(
                !grad.is_sparse()
                    && !grad.is_mkldnn()
                    && matches!(
                        kind,
                        Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double
                    ),
                "GradScaler requires dense FP16, BF16, FP32 or FP64 gradients"
            );
            batches
                .entry(grad.device())
                .or_default()
                .entry(kind)
                .or_default()
                .push(grad);
        }
        ensure!(
            !batches.is_empty(),
            "GradScaler found no gradients to unscale"
        );

        let scale_device = self.scale.device();
        let inv_scale = self
            .scale
            .f_to_kind(Kind::Double)?
            .f_reciprocal()?
            .f_to_kind(Kind::Float)?;
        let mut found_inf = Tensor::f_zeros([], (Kind::Float, scale_device))?;
        for (device, by_kind) in batches {
            let mut flag = Tensor::f_zeros([], (Kind::Float, device))?;
            let inv_scale = inv_scale.f_to_device(device)?;
            for mut gradients in by_kind.into_values() {
                foreach_non_finite_check_and_unscale_(&mut gradients, &mut flag, &inv_scale)?;
            }
            found_inf = found_inf.f_maximum(&flag.f_to_device(scale_device)?)?;
        }
        Ok(found_inf)
    }
}

fn validate_device(device: Device) -> Result<()> {
    ensure!(
        matches!(device, Device::Cpu | Device::Cuda(_)),
        "GradScaler requires CPU or CUDA, got {device:?}"
    );
    Ok(())
}

/// Unscaled gradients for the optimizer borrowed by `GradScaler::unscale`.
/// If dropped before stepping, clear gradients and discard the iteration.
#[must_use = "step this handle after inspecting or clipping the gradients"]
pub struct UnscaledGradients<'a, O: ?Sized> {
    scaler: &'a mut GradScaler,
    optimizer: &'a mut O,
    found_inf: Tensor,
}

impl<O: Optimizer + ?Sized> UnscaledGradients<'_, O> {
    /// Returns parameter handles for inspecting or clipping gradients.
    pub fn trainable_variables(&self) -> Vec<Tensor> {
        self.optimizer.trainable_variables()
    }

    /// Steps the optimizer if all gradients were finite.
    pub fn step(self) -> Result<bool> {
        let finite = self.found_inf.f_double_value(&[])? == 0.0;
        if finite {
            self.optimizer
                .step(None)
                .context("GradScaler optimizer step")?;
        }
        self.scaler.iteration = Iteration::Stepped(self.found_inf);
        Ok(finite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torch::optim::sgd::{Sgd, SgdConfig};

    #[test]
    fn scales_skips_and_resumes_training() -> Result<()> {
        for fused in [false, true] {
            check_training(Device::Cpu, fused)?;
            if tch::Cuda::is_available() {
                check_training(Device::Cuda(0), fused)?;
            }
        }
        Ok(())
    }

    fn check_training(device: Device, fused: bool) -> Result<()> {
        let config = GradScalerConfig {
            init_scale: 8.0,
            growth_interval: 2,
            ..Default::default()
        };
        let mut scaler = GradScaler::new(device, config)?;
        let left = Tensor::f_ones([], (Kind::Float, device))?.set_requires_grad(true);
        let right = Tensor::f_ones([], (Kind::Double, device))?.set_requires_grad(true);
        let mut optimizer = Sgd::new(
            [left.shallow_clone(), right.shallow_clone()],
            SgdConfig {
                lr: 0.25,
                fused,
                ..Default::default()
            },
        )?;
        assert!(scaler.update().is_err());
        assert!(scaler.step(&mut optimizer).is_err());

        // Accumulate gradients from two scaled losses before explicitly unscaling.
        for _ in 0..2 {
            scaler.scale(&left.f_add(&right)?)?.f_backward()?;
        }
        assert_eq!(left.f_grad()?.f_double_value(&[])?, 16.0);
        let unscaled = scaler.unscale(&mut optimizer)?;
        assert_eq!(
            unscaled.trainable_variables()[0]
                .f_grad()?
                .f_double_value(&[])?,
            2.0
        );
        assert!(unscaled.step()?);
        assert!(scaler.step(&mut optimizer).is_err());
        scaler.update()?;
        assert_eq!(left.f_double_value(&[])?, 0.5);
        assert_eq!(right.f_double_value(&[])?, 0.5);

        let state = scaler.state_dict()?;
        assert_eq!(state.growth_tracker, 1);
        let encoded = serde_json::to_string(&state)?;
        let mut resumed = GradScaler::new(device, GradScalerConfig::default())?;
        resumed.load_state_dict(&serde_json::from_str(&encoded)?)?;
        assert_eq!(resumed.state_dict()?, state);

        optimizer.zero_grad();
        resumed.scale(&left.f_add(&right)?)?.f_backward()?;
        assert!(resumed.step(&mut optimizer)?);
        resumed.update()?;
        assert_eq!(resumed.get_scale()?, 16.0);
        assert_eq!(left.f_double_value(&[])?, 0.25);
        assert_eq!(right.f_double_value(&[])?, 0.25);

        optimizer.zero_grad();
        let invalid = left.f_add(&right.f_mul_scalar(f64::INFINITY)?)?;
        resumed.scale(&invalid)?.f_backward()?;
        assert!(!resumed.step(&mut optimizer)?);
        resumed.update()?;
        assert_eq!(resumed.get_scale()?, 8.0);
        assert_eq!(resumed.state_dict()?.growth_tracker, 0);
        assert_eq!(left.f_double_value(&[])?, 0.25);
        assert_eq!(right.f_double_value(&[])?, 0.25);

        optimizer.zero_grad();
        resumed.scale(&left)?.f_backward()?;
        drop(resumed.unscale(&mut optimizer)?);
        assert!(resumed.step(&mut optimizer).is_err());
        optimizer.zero_grad();
        resumed.discard_iteration();
        resumed.scale(&left)?.f_backward()?;
        assert!(resumed.step(&mut optimizer)?);
        resumed.update()?;
        Ok(())
    }
}
