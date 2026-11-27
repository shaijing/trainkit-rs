//! PyTorch-style Adadelta optimizer.

use anyhow::{Result, ensure};
use tch::Tensor;

use super::adaptive::{
    Algorithm, ParameterState, config, gradient, moving_square, nonnegative, zeros,
};

config!(AdadeltaConfig, Adadelta, AdadeltaState, {
    lr: f64 = 1.0, rho: f64 = 0.9, eps: f64 = 1e-6, weight_decay: f64 = 0.0, maximize: bool = false
});

impl Algorithm for AdadeltaConfig {
    const NAME: &'static str = "adadelta";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("eps", self.eps),
            ("weight decay", self.weight_decay),
        ])?;
        ensure!((0.0..=1.0).contains(&self.rho), "rho must be in [0, 1]");
        Ok(())
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let avg = moving_square(&s.buffers[0], &g, self.rho)?;
        let delta = s.buffers[1]
            .f_add_scalar(self.eps)?
            .f_sqrt()?
            .f_div(&avg.f_add_scalar(self.eps)?.f_sqrt()?)?
            .f_mul(&g)?;
        s.buffers[1] = moving_square(&s.buffers[1], &delta, self.rho)?;
        s.buffers[0] = avg;
        Ok(p.f_sub(&delta.f_mul_scalar(self.lr)?)?)
    }
}
