//! PyTorch-style RAdam optimizer.

use anyhow::Result;
use tch::Tensor;

use super::adaptive::{
    Algorithm, ParameterState, betas, config, decay, moving_square, nonnegative, zeros,
};

config!(RAdamConfig, RAdam, RAdamState, {
    lr: f64 = 1e-3, betas: (f64, f64) = (0.9, 0.999), eps: f64 = 1e-8, weight_decay: f64 = 0.0, decoupled_weight_decay: bool = false, maximize: bool = false
});

impl Algorithm for RAdamConfig {
    const NAME: &'static str = "radam";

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
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] = moving_square(&s.buffers[1], &g, b)?;
        let mut update = s.buffers[0]
            .f_div_scalar(1.0 - a.powf(step))?
            .f_mul_scalar(self.lr)?;
        let power = b.powf(step);
        let correction = 1.0 - power;
        let limit = 2.0 / (1.0 - b) - 1.0;
        let rho = limit - 2.0 * step * power / correction;
        if rho > 5.0 {
            let rect =
                ((rho - 4.0) * (rho - 2.0) * limit / ((limit - 4.0) * (limit - 2.0) * rho)).sqrt();
            let denom = s.buffers[1].f_sqrt()?.f_add_scalar(self.eps)?;
            update = update
                .f_div(&denom)?
                .f_mul_scalar(correction.sqrt() * rect)?;
        }
        Ok(p.f_sub(&update)?)
    }
}
