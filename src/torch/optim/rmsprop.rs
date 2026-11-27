//! PyTorch-style Rmsprop optimizer.

use anyhow::Result;
use tch::Tensor;

use super::adaptive::{
    Algorithm, ParameterState, config, gradient, moving_square, nonnegative, zeros,
};

config!(RmspropConfig, Rmsprop, RmspropState, {
    lr: f64 = 1e-2, alpha: f64 = 0.99, eps: f64 = 1e-8, weight_decay: f64 = 0.0, momentum: f64 = 0.0, centered: bool = false, maximize: bool = false
});

impl Algorithm for RmspropConfig {
    const NAME: &'static str = "rmsprop";

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("alpha", self.alpha),
            ("eps", self.eps),
            ("weight decay", self.weight_decay),
            ("momentum", self.momentum),
        ])
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(
            p,
            1 + usize::from(self.centered) + usize::from(self.momentum > 0.0),
        )
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        s.buffers[0] = moving_square(&s.buffers[0], &g, self.alpha)?;
        let variance = if self.centered {
            s.buffers[1] = s.buffers[1].f_lerp(&g, 1.0 - self.alpha)?;
            s.buffers[0].f_sub(&s.buffers[1].f_square()?)?
        } else {
            s.buffers[0].shallow_clone()
        };
        let direction = g.f_div(&variance.f_sqrt()?.f_add_scalar(self.eps)?)?;
        let direction = if self.momentum > 0.0 {
            let buffer = &mut s.buffers[1 + usize::from(self.centered)];
            *buffer = buffer.f_mul_scalar(self.momentum)?.f_add(&direction)?;
            buffer.shallow_clone()
        } else {
            direction
        };
        Ok(p.f_sub(&direction.f_mul_scalar(self.lr)?)?)
    }
}
