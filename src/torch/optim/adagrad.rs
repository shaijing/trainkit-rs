//! PyTorch-style Adagrad optimizer.

use anyhow::{Result, ensure};
use tch::Tensor;

use super::adaptive::{Algorithm, ParameterState, config, gradient, nonnegative, sparse_values};

config!(AdagradConfig, Adagrad, AdagradState, {
    lr: f64 = 1e-2, lr_decay: f64 = 0.0, weight_decay: f64 = 0.0, initial_accumulator_value: f64 = 0.0, eps: f64 = 1e-10, maximize: bool = false
});

impl Algorithm for AdagradConfig {
    const NAME: &'static str = "adagrad";
    const SPARSE_GRAD: bool = true;
    const EAGER_STATE: bool = true;

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("lr decay", self.lr_decay),
            ("weight decay", self.weight_decay),
            ("initial accumulator", self.initial_accumulator_value),
            ("eps", self.eps),
        ])
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![p.f_full_like(self.initial_accumulator_value)?])
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        ensure!(
            !g.is_sparse() || self.weight_decay == 0.0,
            "Adagrad weight decay requires dense gradients"
        );
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let lr = self.lr / (1.0 + (s.step - 1) as f64 * self.lr_decay);
        if g.is_sparse() {
            let mask = g.f_coalesce()?;
            let values = mask.f_values()?;
            s.buffers[0] = s.buffers[0].f_add(&sparse_values(&mask, &values.f_square()?)?)?;
            let denom = s.buffers[0]
                .f_sparse_mask(&mask)?
                .f_values()?
                .f_sqrt()?
                .f_add_scalar(self.eps)?;
            let delta = sparse_values(&mask, &values.f_div(&denom)?.f_mul_scalar(-lr)?)?;
            return Ok(p.f_add(&delta)?);
        }
        s.buffers[0] = s.buffers[0].f_add(&g.f_square()?)?;
        let denom = s.buffers[0].f_sqrt()?.f_add_scalar(self.eps)?;
        Ok(p.f_sub(&g.f_div(&denom)?.f_mul_scalar(lr)?)?)
    }
}
