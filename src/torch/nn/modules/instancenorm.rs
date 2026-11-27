//! Instance normalization with optional affine parameters and running statistics.

use anyhow::{Result, ensure};
use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct InstanceNormConfig {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
}

impl Default for InstanceNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: false,
            track_running_stats: false,
        }
    }
}

#[derive(Debug)]
pub struct InstanceNorm<const D: usize> {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    num_features: i64,
    config: InstanceNormConfig,
}

pub type InstanceNorm1d = InstanceNorm<1>;
pub type InstanceNorm2d = InstanceNorm<2>;
pub type InstanceNorm3d = InstanceNorm<3>;

impl<const D: usize> InstanceNorm<D> {
    pub fn new(path: &nn::Path<'_>, num_features: i64, config: InstanceNormConfig) -> Result<Self> {
        ensure!(
            (1..=3).contains(&D) && num_features > 0,
            "invalid InstanceNorm dimensions"
        );
        ensure!(
            config.eps.is_finite() && config.eps >= 0.0,
            "invalid InstanceNorm epsilon"
        );
        ensure!(
            (0.0..=1.0).contains(&config.momentum),
            "invalid InstanceNorm momentum"
        );
        let weight = config
            .affine
            .then(|| path.f_ones("weight", &[num_features]))
            .transpose()?;
        let bias = config
            .affine
            .then(|| path.f_zeros("bias", &[num_features]))
            .transpose()?;
        let (running_mean, running_var) = if config.track_running_stats {
            let options = (path.kind(), path.device());
            let mean = path.add(
                "running_mean",
                Tensor::f_zeros([num_features], options)?,
                false,
            );
            let var = path.add(
                "running_var",
                Tensor::f_ones([num_features], options)?,
                false,
            );
            // Retain the PyTorch state_dict key; instance norm does not increment it.
            let _ = path.add(
                "num_batches_tracked",
                Tensor::f_zeros([], (tch::Kind::Int64, path.device()))?,
                false,
            );
            (Some(mean), Some(var))
        } else {
            (None, None)
        };
        Ok(Self {
            weight,
            bias,
            running_mean,
            running_var,
            num_features,
            config,
        })
    }

    pub fn f_forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        let dim = input.dim();
        ensure!(
            dim == D + 1 || dim == D + 2,
            "incorrect input rank for InstanceNorm{D}d"
        );
        let unbatched = dim == D + 1;
        let features = input.size()[usize::from(!unbatched)];
        ensure!(
            features == self.num_features
                || (!self.config.affine && !self.config.track_running_stats),
            "incorrect channel count for InstanceNorm{D}d"
        );
        let input = if unbatched {
            input.f_unsqueeze(0)?
        } else {
            input.shallow_clone()
        };
        let result = input.f_instance_norm(
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            train || !self.config.track_running_stats,
            self.config.momentum,
            self.config.eps,
            true,
        )?;
        Ok(if unbatched {
            result.f_squeeze_dim(0)?
        } else {
            result
        })
    }
}

impl<const D: usize> nn::ModuleT for InstanceNorm<D> {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.f_forward_t(xs, train).expect("InstanceNorm forward")
    }
}
