//! Tensor flattening and unflattening.

use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct Flatten {
    pub start_dim: i64,
    pub end_dim: i64,
}
impl Default for Flatten {
    fn default() -> Self {
        Self {
            start_dim: 1,
            end_dim: -1,
        }
    }
}
impl nn::Module for Flatten {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.flatten(self.start_dim, self.end_dim)
    }
}

#[derive(Debug, Clone)]
pub struct Unflatten {
    pub dim: i64,
    pub sizes: Vec<i64>,
}
impl nn::Module for Unflatten {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.unflatten(self.dim, &self.sizes[..])
    }
}
