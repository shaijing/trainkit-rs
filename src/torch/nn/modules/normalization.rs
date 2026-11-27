//! Normalization layers with optional affine parameters and running statistics.

use anyhow::{Result, ensure};
use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct RmsNormConfig {
    pub eps: Option<f64>,
    pub elementwise_affine: bool,
}

impl Default for RmsNormConfig {
    fn default() -> Self {
        Self {
            eps: None,
            elementwise_affine: true,
        }
    }
}

#[derive(Debug)]
pub struct RmsNorm {
    pub weight: Option<Tensor>,
    pub normalized_shape: Vec<i64>,
    eps: Option<f64>,
}

impl RmsNorm {
    pub fn new(
        path: &nn::Path<'_>,
        shape: impl Into<Vec<i64>>,
        config: RmsNormConfig,
    ) -> Result<Self> {
        let normalized_shape = shape.into();
        ensure!(
            !normalized_shape.is_empty() && normalized_shape.iter().all(|&dim| dim > 0),
            "RMSNorm normalized shape must have positive dimensions"
        );
        ensure!(
            config.eps.is_none_or(|eps| eps.is_finite() && eps >= 0.0),
            "invalid RMSNorm epsilon"
        );
        let weight = config
            .elementwise_affine
            .then(|| path.f_ones("weight", &normalized_shape))
            .transpose()?;
        Ok(Self {
            weight,
            normalized_shape,
            eps: config.eps,
        })
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.f_rms_norm(&self.normalized_shape[..], self.weight.as_ref(), self.eps)?)
    }
}

impl nn::Module for RmsNorm {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("RMSNorm forward")
    }
}
