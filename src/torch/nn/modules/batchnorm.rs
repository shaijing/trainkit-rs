//! Batch normalization with running statistics and optional synchronized moments.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor, nn, no_grad_guard};

/// A process-group sum collective for synchronized batch normalization.
///
/// All ranks must execute the same calls in forward and backward. The
/// implementation must sum inputs on all ranks and expose an autograd backward
/// that also sums upstream gradients. Input and output shape, dtype and device
/// must match.
pub trait SyncBatchNormCollective {
    fn all_sum(&self, input: &Tensor) -> Result<Tensor>;
}

#[derive(Debug, Clone, Copy)]
pub struct SyncBatchNormConfig {
    pub eps: f64,
    /// `None` uses a cumulative moving average.
    pub momentum: Option<f64>,
    pub affine: bool,
    pub track_running_stats: bool,
}

impl Default for SyncBatchNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: Some(0.1),
            affine: true,
            track_running_stats: true,
        }
    }
}

#[derive(Debug)]
pub struct SyncBatchNorm {
    pub weight: Option<Tensor>,
    pub bias: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    pub num_batches_tracked: Option<Tensor>,
    num_features: i64,
    config: SyncBatchNormConfig,
}

impl SyncBatchNorm {
    pub fn new(
        path: &nn::Path<'_>,
        num_features: i64,
        config: SyncBatchNormConfig,
    ) -> Result<Self> {
        ensure!(
            num_features > 0,
            "batch normalization requires positive num_features"
        );
        ensure!(
            config.eps.is_finite() && config.eps >= 0.0,
            "invalid batch normalization epsilon"
        );
        ensure!(
            config.momentum.is_none_or(|m| (0.0..=1.0).contains(&m)),
            "invalid batch normalization momentum"
        );
        let weight = config
            .affine
            .then(|| path.f_ones("weight", &[num_features]))
            .transpose()?;
        let bias = config
            .affine
            .then(|| path.f_zeros("bias", &[num_features]))
            .transpose()?;
        let (running_mean, running_var, num_batches_tracked) = if config.track_running_stats {
            let opts = (path.kind(), path.device());
            (
                Some(path.add(
                    "running_mean",
                    Tensor::f_zeros([num_features], opts)?,
                    false,
                )),
                Some(path.add("running_var", Tensor::f_ones([num_features], opts)?, false)),
                Some(path.add(
                    "num_batches_tracked",
                    Tensor::f_zeros([], (Kind::Int64, path.device()))?,
                    false,
                )),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            weight,
            bias,
            running_mean,
            running_var,
            num_batches_tracked,
            num_features,
            config,
        })
    }

    /// Uses local batch normalization when no collective is supplied. Synced
    /// moments are used only in training; evaluation reads running buffers.
    pub fn f_forward_t(
        &self,
        input: &Tensor,
        train: bool,
        collective: Option<&dyn SyncBatchNormCollective>,
    ) -> Result<Tensor> {
        let shape = input.size();
        ensure!(
            shape.len() >= 2 && shape[1] == self.num_features,
            "batch normalization channel mismatch"
        );
        let stats = train || !self.config.track_running_stats;
        let local_count = input.numel() / usize::try_from(self.num_features)?;
        if train && let Some(collective) = collective {
            return self.synchronized(input, local_count, collective);
        }
        ensure!(
            !stats || local_count != 1,
            "batch normalization requires more than one value per channel"
        );
        let momentum = self.momentum(train)?;
        Ok(input.f_batch_norm(
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            stats,
            momentum,
            self.config.eps,
            true,
        )?)
    }

    fn momentum(&self, train: bool) -> Result<f64> {
        if train && let Some(tracked) = &self.num_batches_tracked {
            let _guard = no_grad_guard();
            let mut tracked = tracked.shallow_clone();
            let _ = tracked.f_add_scalar_(1)?;
            if self.config.momentum.is_none() {
                return Ok((tracked.f_int64_value(&[])? as f64).recip());
            }
        }
        Ok(self.config.momentum.unwrap_or(0.0))
    }

    fn synchronized(
        &self,
        input: &Tensor,
        local_count: usize,
        collective: &dyn SyncBatchNormCollective,
    ) -> Result<Tensor> {
        let kind = input.f_kind()?;
        let stats_kind = match kind {
            Kind::Half | Kind::BFloat16 => Kind::Float,
            Kind::Float | Kind::Double => kind,
            _ => anyhow::bail!("synchronized batch normalization requires a floating-point input"),
        };
        let reduce = |tensor: &Tensor| -> Result<Tensor> {
            let result = collective.all_sum(tensor)?;
            ensure!(
                result.size() == tensor.size()
                    && result.device() == tensor.device()
                    && result.f_kind()? == tensor.f_kind()?,
                "batch normalization collective returned incompatible tensor"
            );
            Ok(result)
        };
        let x = input.f_to_kind(stats_kind)?;
        let dims: Vec<i64> = (0..i64::try_from(x.dim())?)
            .filter(|&dim| dim != 1)
            .collect();
        let mut broadcast = vec![1; x.dim()];
        broadcast[1] = self.num_features;
        let counts = Tensor::f_full([1], local_count as f64, (stats_kind, x.device()))?;
        let sum = x.f_sum_dim_intlist(&dims[..], false, None)?;
        let totals = reduce(&Tensor::f_cat(&[sum, counts], 0)?)?;
        let count = totals.f_get(self.num_features)?.f_double_value(&[])?;
        ensure!(
            count.is_finite() && count > 1.0,
            "synchronized batch normalization requires more than one value per channel"
        );
        let mean = totals
            .f_narrow(0, 0, self.num_features)?
            .f_div_scalar(count)?;
        let centered = x.f_sub(&mean.f_reshape(&broadcast[..])?)?;
        let m2 = reduce(
            &centered
                .f_square()?
                .f_sum_dim_intlist(&dims[..], false, None)?,
        )?;
        let variance = m2.f_div_scalar(count)?;

        if let (Some(mean_buffer), Some(var_buffer)) = (&self.running_mean, &self.running_var) {
            let momentum = self.momentum(true)?;
            let _guard = no_grad_guard();
            let mut mean_buffer = mean_buffer.shallow_clone();
            let mut var_buffer = var_buffer.shallow_clone();
            let mean_next =
                mean_buffer.f_lerp(&mean.f_to_kind(mean_buffer.f_kind()?)?, momentum)?;
            let unbiased = m2
                .f_div_scalar(count - 1.0)?
                .f_to_kind(var_buffer.f_kind()?)?;
            let var_next = var_buffer.f_lerp(&unbiased, momentum)?;
            mean_buffer.f_copy_(&mean_next)?;
            var_buffer.f_copy_(&var_next)?;
        }
        let mut output = centered.f_mul(
            &variance
                .f_add_scalar(self.config.eps)?
                .f_rsqrt()?
                .f_reshape(&broadcast[..])?,
        )?;
        if let (Some(weight), Some(bias)) = (&self.weight, &self.bias) {
            output = output
                .f_mul(&weight.f_reshape(&broadcast[..])?)?
                .f_add(&bias.f_reshape(&broadcast[..])?)?;
        }
        Ok(output.f_to_kind(kind)?)
    }
}

impl nn::ModuleT for SyncBatchNorm {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.f_forward_t(xs, train, None)
            .expect("batch normalization forward")
    }
}
