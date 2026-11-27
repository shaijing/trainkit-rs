//! PyTorch-style Adamax optimizer.

use anyhow::Result;
use tch::Tensor;

use super::adaptive::{Algorithm, ParameterState, betas, config, gradient, nonnegative, zeros};

config!(AdamaxConfig, Adamax, AdamaxState, {
    lr: f64 = 2e-3, betas: (f64, f64) = (0.9, 0.999), eps: f64 = 1e-8, weight_decay: f64 = 0.0, maximize: bool = false
});

impl Algorithm for AdamaxConfig {
    const NAME: &'static str = "adamax";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        betas(self.betas)?;
        nonnegative(&[
            ("lr", self.lr),
            ("eps", self.eps),
            ("weight decay", self.weight_decay),
        ])
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let (a, b) = self.betas;
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] = s.buffers[1]
            .f_mul_scalar(b)?
            .f_maximum(&g.f_abs()?.f_add_scalar(self.eps)?)?;
        let lr = self.lr / (1.0 - a.powf(s.step as f64));
        Ok(p.f_sub(&s.buffers[0].f_div(&s.buffers[1])?.f_mul_scalar(lr)?)?)
    }
}
