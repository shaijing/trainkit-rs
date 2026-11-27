//! PyTorch-style Asgd optimizer.

use anyhow::Result;
use tch::Tensor;

use super::adaptive::{Algorithm, ParameterState, config, gradient, nonnegative, zeros};

config!(AsgdConfig, Asgd, AsgdState, {
    lr: f64 = 1e-2, lambd: f64 = 1e-4, alpha: f64 = 0.75, t0: f64 = 1e6, weight_decay: f64 = 0.0, maximize: bool = false
});

impl Algorithm for AsgdConfig {
    const NAME: &'static str = "asgd";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("lambda", self.lambd),
            ("alpha", self.alpha),
            ("t0", self.t0),
            ("weight decay", self.weight_decay),
        ])
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 1)
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let [eta, mu] = if s.step == 1 {
            [self.lr as f32 as f64, 1.0]
        } else {
            s.scalars
        };
        let updated = p
            .f_mul_scalar(1.0 - self.lambd * eta)?
            .f_sub(&g.f_mul_scalar(eta)?)?;
        s.buffers[0] = if mu == 1.0 {
            updated.shallow_clone()
        } else {
            s.buffers[0].f_lerp(&updated, mu)?
        };
        let step = s.step as f64;
        let eta = self.lr / (1.0 + self.lambd * self.lr * step).powf(self.alpha);
        let mu = (step - self.t0).max(1.0).recip();
        s.scalars = [eta as f32 as f64, mu as f32 as f64];
        Ok(updated)
    }
}

impl Asgd {
    /// Returns averaged weights in parameter-group order. Parameters that have
    /// never received a gradient do not have an average yet.
    pub fn averaged_parameters(&self) -> Result<Vec<Option<Tensor>>> {
        self.parameter_states()
            .map(|(param, state)| {
                state
                    .map(|state| {
                        let average = state.buffers[0].f_detach_copy()?;
                        if param.is_complex() {
                            Ok(average.f_view_as_complex()?)
                        } else {
                            Ok(average)
                        }
                    })
                    .transpose()
            })
            .collect()
    }
}
