//! Constant, reflection, replication, and circular padding.

use anyhow::Result;
use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub enum PaddingMode {
    Constant(f64),
    Reflect,
    Replicate,
    Circular,
}

/// Padding pairs in PyTorch order, starting with the last dimension.
#[derive(Debug, Clone)]
pub struct Pad {
    pub padding: Vec<i64>,
    pub mode: PaddingMode,
}

impl Pad {
    pub fn new(padding: impl Into<Vec<i64>>, mode: PaddingMode) -> Self {
        Self {
            padding: padding.into(),
            mode,
        }
    }

    pub fn f_forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (mode, value) = match self.mode {
            PaddingMode::Constant(value) => ("constant", Some(value)),
            PaddingMode::Reflect => ("reflect", None),
            PaddingMode::Replicate => ("replicate", None),
            PaddingMode::Circular => ("circular", None),
        };
        Ok(xs.f_pad(&self.padding[..], mode, value)?)
    }
}

impl nn::Module for Pad {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("padding forward")
    }
}
