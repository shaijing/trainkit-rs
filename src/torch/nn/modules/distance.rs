//! Pairwise vector similarity and distances.

use anyhow::Result;
use tch::Tensor;

#[derive(Debug, Clone, Copy)]
pub struct CosineSimilarity {
    pub dim: i64,
    pub eps: f64,
}

impl Default for CosineSimilarity {
    fn default() -> Self {
        Self { dim: 1, eps: 1e-8 }
    }
}

impl CosineSimilarity {
    pub fn f_forward(&self, x1: &Tensor, x2: &Tensor) -> Result<Tensor> {
        Ok(Tensor::f_cosine_similarity(x1, x2, self.dim, self.eps)?)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PairwiseDistance {
    pub p: f64,
    pub eps: f64,
    pub keepdim: bool,
}

impl Default for PairwiseDistance {
    fn default() -> Self {
        Self {
            p: 2.0,
            eps: 1e-6,
            keepdim: false,
        }
    }
}

impl PairwiseDistance {
    pub fn f_forward(&self, x1: &Tensor, x2: &Tensor) -> Result<Tensor> {
        Ok(Tensor::f_pairwise_distance(
            x1,
            x2,
            self.p,
            self.eps,
            self.keepdim,
        )?)
    }
}
