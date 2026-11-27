//! PyTorch-style factored second-moment optimizer.

use anyhow::{Result, bail, ensure};
use tch::{Kind, Tensor};

use super::adaptive::{Algorithm, ParameterState, config, gradient, nonnegative, zeros};

config!(AdafactorConfig, Adafactor, AdafactorState, {
    lr: f64 = 1e-2,
    beta2_decay: f64 = -0.8,
    eps: (Option<f64>, f64) = (None, 1e-3),
    d: f64 = 1.0,
    weight_decay: f64 = 0.0,
    maximize: bool = false,
});

impl Algorithm for AdafactorConfig {
    const NAME: &'static str = "adafactor";
    const COMPLEX: bool = false;

    fn lr(&mut self) -> &mut f64 {
        &mut self.lr
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("eps1", self.eps.0.unwrap_or(0.0)),
            ("eps2", self.eps.1),
            ("weight decay", self.weight_decay),
        ])?;
        ensure!(
            self.beta2_decay.is_finite() && self.beta2_decay <= 0.0,
            "beta2 decay must be non-positive"
        );
        ensure!(
            self.d.is_finite() && self.d >= 1.0,
            "Adafactor clipping threshold must be at least 1"
        );
        Ok(())
    }

    fn init(self, p: &Tensor) -> Result<Vec<Tensor>> {
        let dims = p.dim();
        if dims < 2 {
            return zeros(p, 1);
        }
        let mut row = p.size();
        let mut col = row.clone();
        row[dims - 1] = 1;
        col[dims - 2] = 1;
        let options = (p.f_kind()?, p.device());
        Ok(vec![
            Tensor::f_zeros(&row[..], options)?,
            Tensor::f_zeros(&col[..], options)?,
        ])
    }

    fn update(self, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        ensure!(p.numel() > 0, "Adafactor needs nonempty parameters");
        let g = gradient(p, g, self.maximize, 0.0)?;
        let eps1 = match self.eps.0 {
            Some(eps) => eps,
            None => match p.f_kind()? {
                Kind::Double => f64::EPSILON,
                Kind::Float => f64::from(f32::EPSILON),
                Kind::Half => 2f64.powi(-10),
                Kind::BFloat16 => 2f64.powi(-7),
                kind => bail!("unsupported Adafactor dtype {kind:?}"),
            },
        };
        let step = s.step as f64;
        let weight = step.powf(self.beta2_decay);
        let size = p.size();
        let dims = size.len();
        let variance = if dims > 1 {
            let row = g
                .f_norm_scalaropt_dim(2, [-1], true)?
                .f_square()?
                .f_div_scalar(size[dims - 1])?;
            let col = g
                .f_norm_scalaropt_dim(2, [-2], true)?
                .f_square()?
                .f_div_scalar(size[dims - 2])?;
            s.buffers[0] = s.buffers[0].f_lerp(&row, weight)?;
            s.buffers[1] = s.buffers[1].f_lerp(&col, weight)?;
            let avg = s.buffers[0]
                .f_mean_dim(&[-2i64][..], true, None)?
                .f_clamp_min(eps1)?;
            s.buffers[0].f_matmul(&s.buffers[1])?.f_div(&avg)?
        } else {
            s.buffers[0] = s.buffers[0].f_lerp(&g.f_square()?, weight)?;
            s.buffers[0].shallow_clone()
        };
        let update = variance.f_clamp_min(eps1 * eps1)?.f_rsqrt()?.f_mul(&g)?;
        let rms_divisor = (p.numel() as f64).sqrt();
        let alpha = self
            .eps
            .1
            .max(p.f_norm()?.f_double_value(&[])? / rms_divisor)
            * self.lr.min(step.sqrt().recip());
        let clip = (update.f_norm()?.f_double_value(&[])? / (rms_divisor * self.d)).max(1.0);
        Ok(p.f_mul_scalar(1.0 - self.lr * self.weight_decay)?
            .f_sub(&update.f_mul_scalar(alpha / clip)?)?)
    }
}
