//! Patch extraction and reconstruction.

use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct PatchConfig {
    pub kernel_size: [i64; 2],
    pub dilation: [i64; 2],
    pub padding: [i64; 2],
    pub stride: [i64; 2],
}

impl PatchConfig {
    pub fn new(kernel_size: [i64; 2]) -> Self {
        Self {
            kernel_size,
            dilation: [1; 2],
            padding: [0; 2],
            stride: [1; 2],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Unfold {
    pub config: PatchConfig,
}
impl nn::Module for Unfold {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let c = self.config;
        xs.im2col(c.kernel_size, c.dilation, c.padding, c.stride)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Fold {
    pub output_size: [i64; 2],
    pub config: PatchConfig,
}
impl nn::Module for Fold {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let c = self.config;
        xs.col2im(
            self.output_size,
            c.kernel_size,
            c.dilation,
            c.padding,
            c.stride,
        )
    }
}
