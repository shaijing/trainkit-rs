//! PyTorch-style Rprop optimizer.

use anyhow::{Result, ensure};
use tch::Tensor;

use super::adaptive::{Algorithm, ParameterState, config, gradient, nonnegative};

config!(RpropConfig, Rprop, RpropState, {
    lr: f64 = 1e-2, etas: (f64, f64) = (0.5, 1.2), step_sizes: (f64, f64) = (1e-6, 50.0), maximize: bool = false
});

impl Algorithm for RpropConfig {
    const NAME: &'static str = "rprop";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("minimum step", self.step_sizes.0),
            ("maximum step", self.step_sizes.1),
        ])?;
        ensure!(
            self.etas.0 > 0.0 && self.etas.0 < 1.0 && self.etas.1.is_finite() && self.etas.1 > 1.0,
            "invalid Rprop etas"
        );
        ensure!(
            self.step_sizes.0 <= self.step_sizes.1,
            "invalid Rprop step sizes"
        );
        Ok(())
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![p.f_zeros_like()?, p.f_full_like(self.lr)?])
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, 0.0)?;
        let sign = g.f_mul(&s.buffers[0])?.f_sign()?;
        let negative = sign.f_lt(0)?;
        let factors = sign
            .f_masked_fill(&sign.f_gt(0)?, self.etas.1)?
            .f_masked_fill(&negative, self.etas.0)?
            .f_masked_fill(&sign.f_eq(0)?, 1.0)?;
        s.buffers[1] = s.buffers[1]
            .f_mul(&factors)?
            .f_clamp(self.step_sizes.0, self.step_sizes.1)?;
        s.buffers[0] = g.f_masked_fill(&negative, 0.0)?;
        Ok(p.f_sub(&s.buffers[0].f_sign()?.f_mul(&s.buffers[1])?)?)
    }
}
