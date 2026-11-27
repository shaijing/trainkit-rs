//! PyTorch-style NAdam optimizer.

use anyhow::Result;
use tch::Tensor;

use super::adaptive::{
    Algorithm, ParameterState, betas, config, decay, moving_square, nonnegative, zeros,
};

config!(NAdamConfig, NAdam, NAdamState, {
    lr: f64 = 2e-3, betas: (f64, f64) = (0.9, 0.999), eps: f64 = 1e-8, weight_decay: f64 = 0.0, momentum_decay: f64 = 4e-3, decoupled_weight_decay: bool = false, maximize: bool = false
});

impl Algorithm for NAdamConfig {
    const NAME: &'static str = "nadam";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        betas(self.betas)?;
        nonnegative(&[
            ("lr", self.lr),
            ("eps", self.eps),
            ("weight decay", self.weight_decay),
            ("momentum decay", self.momentum_decay),
        ])
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let (p, g) = decay(
            p,
            g,
            self.maximize,
            self.lr,
            self.weight_decay,
            self.decoupled_weight_decay,
        )?;
        let (a, b) = self.betas;
        let step = s.step as f64;
        let mu = |step| a * (1.0 - 0.5 * 0.96_f64.powf(step * self.momentum_decay));
        let (mu, next) = (mu(step), mu(step + 1.0));
        let product = if s.step == 1 { 1.0 } else { s.scalars[0] };
        let product = (product as f32 * mu as f32) as f64;
        s.scalars[0] = product;
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] = moving_square(&s.buffers[1], &g, b)?;
        let denom = s.buffers[1]
            .f_div_scalar(1.0 - b.powf(step))?
            .f_sqrt()?
            .f_add_scalar(self.eps)?;
        let grad_factor = self.lr * (1.0 - mu) / (1.0 - product);
        let moment_factor = self.lr * next / (1.0 - product * next);
        Ok(p.f_sub(&g.f_div(&denom)?.f_mul_scalar(grad_factor)?)?
            .f_sub(&s.buffers[0].f_div(&denom)?.f_mul_scalar(moment_factor)?)?)
    }
}
