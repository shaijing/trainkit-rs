//! PyTorch-style SparseAdam optimizer.

use anyhow::{Result, ensure};
use tch::Tensor;

use super::adaptive::{
    Algorithm, ParameterState, betas, config, gradient, nonnegative, sparse_values, zeros,
};

config!(SparseAdamConfig, SparseAdam, SparseAdamState, {
    lr: f64 = 1e-3, betas: (f64, f64) = (0.9, 0.999), eps: f64 = 1e-8, maximize: bool = false
});

impl Algorithm for SparseAdamConfig {
    const NAME: &'static str = "sparse_adam";
    const COMPLEX: bool = false;
    const SPARSE_GRAD: bool = true;
    const DENSE_GRAD: bool = false;

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        betas(self.betas)?;
        nonnegative(&[("lr", self.lr), ("eps", self.eps)])?;
        ensure!(self.eps > 0.0, "SparseAdam requires positive eps");
        Ok(())
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let mask = gradient(p, g, self.maximize, 0.0)?.f_coalesce()?;
        let values = mask.f_values()?;
        if values.numel() == 0 {
            return Ok(p.shallow_clone());
        }
        let (a, b) = self.betas;
        let mean = s.buffers[0].f_sparse_mask(&mask)?.f_values()?;
        let variance = s.buffers[1].f_sparse_mask(&mask)?.f_values()?;
        let delta_mean = values.f_sub(&mean)?.f_mul_scalar(1.0 - a)?;
        let delta_variance = values.f_square()?.f_sub(&variance)?.f_mul_scalar(1.0 - b)?;
        s.buffers[0] = s.buffers[0].f_add(&sparse_values(&mask, &delta_mean)?)?;
        s.buffers[1] = s.buffers[1].f_add(&sparse_values(&mask, &delta_variance)?)?;
        let denom = variance
            .f_add(&delta_variance)?
            .f_sqrt()?
            .f_add_scalar(self.eps)?;
        let step = s.step as f64;
        let lr = self.lr * (1.0 - b.powf(step)).sqrt() / (1.0 - a.powf(step));
        let delta = mean.f_add(&delta_mean)?.f_div(&denom)?.f_mul_scalar(-lr)?;
        Ok(p.f_add(&sparse_values(&mask, &delta)?)?)
    }
}
