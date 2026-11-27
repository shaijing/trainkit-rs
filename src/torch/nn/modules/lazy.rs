//! Shape-inferred modules. Materialize with an example input before loading
//! a checkpoint or constructing an optimizer that allocates state eagerly.

use std::sync::{Mutex, MutexGuard};

use anyhow::{Result, anyhow, ensure};
use tch::{Tensor, nn, no_grad_guard};

#[derive(Debug)]
struct LazyParameters {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl LazyParameters {
    fn new(path: &nn::Path<'_>, bias: bool) -> Result<Self> {
        let weight = path.f_zeros("weight", &[0])?;
        let bias = bias.then(|| path.f_zeros("bias", &[0])).transpose()?;
        Ok(Self { weight, bias })
    }

    fn materialize(&mut self, shape: &[i64], out: i64, fan_in: i64) -> Result<()> {
        if self.weight.dim() != 1 {
            ensure!(
                self.weight.size() == shape,
                "lazy layer input shape changed after initialization"
            );
            return Ok(());
        }
        let _guard = no_grad_guard();
        let bound = (fan_in as f64).sqrt().recip();
        let init = nn::Init::Uniform {
            lo: -bound,
            up: bound,
        };
        let weight = nn::f_init(init, shape, self.weight.device(), self.weight.f_kind()?)?;
        if let Some(bias) = &mut self.bias {
            let value = nn::f_init(init, &[out], bias.device(), bias.f_kind()?)?;
            bias.f_set_data(&value)?;
        }
        self.weight.f_set_data(&weight)?;
        Ok(())
    }
}

fn lock(parameters: &Mutex<LazyParameters>) -> Result<MutexGuard<'_, LazyParameters>> {
    parameters
        .lock()
        .map_err(|_| anyhow!("lazy layer parameters lock poisoned"))
}

#[derive(Debug)]
pub struct LazyLinear {
    parameters: Mutex<LazyParameters>,
    pub out_features: i64,
}

impl LazyLinear {
    pub fn new(path: &nn::Path<'_>, out_features: i64, bias: bool) -> Result<Self> {
        ensure!(out_features > 0, "out_features must be positive");
        Ok(Self {
            parameters: Mutex::new(LazyParameters::new(path, bias)?),
            out_features,
        })
    }

    pub fn is_initialized(&self) -> Result<bool> {
        Ok(lock(&self.parameters)?.weight.dim() == 2)
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        let in_features = input.size().last().copied().unwrap_or(0);
        ensure!(
            in_features > 0,
            "LazyLinear requires a positive last input dimension"
        );
        let mut params = lock(&self.parameters)?;
        params.materialize(
            &[self.out_features, in_features],
            self.out_features,
            in_features,
        )?;
        Ok(input.f_linear(&params.weight, params.bias.as_ref())?)
    }
}

impl nn::Module for LazyLinear {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("lazy linear forward")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LazyConvConfig<const D: usize> {
    pub kernel_size: [i64; D],
    pub stride: [i64; D],
    pub padding: [i64; D],
    pub output_padding: [i64; D],
    pub dilation: [i64; D],
    pub groups: i64,
    pub bias: bool,
}

impl<const D: usize> LazyConvConfig<D> {
    pub fn new(kernel_size: [i64; D]) -> Self {
        Self {
            kernel_size,
            stride: [1; D],
            padding: [0; D],
            output_padding: [0; D],
            dilation: [1; D],
            groups: 1,
            bias: true,
        }
    }
}

#[derive(Debug)]
pub struct LazyConv<const D: usize, const TRANSPOSED: bool = false> {
    parameters: Mutex<LazyParameters>,
    pub out_channels: i64,
    config: LazyConvConfig<D>,
}

pub type LazyConv1d = LazyConv<1>;
pub type LazyConv2d = LazyConv<2>;
pub type LazyConv3d = LazyConv<3>;
pub type LazyConvTranspose1d = LazyConv<1, true>;
pub type LazyConvTranspose2d = LazyConv<2, true>;
pub type LazyConvTranspose3d = LazyConv<3, true>;

impl<const D: usize, const TRANSPOSED: bool> LazyConv<D, TRANSPOSED> {
    pub fn new(path: &nn::Path<'_>, out_channels: i64, config: LazyConvConfig<D>) -> Result<Self> {
        ensure!(
            (1..=3).contains(&D)
                && out_channels > 0
                && config.groups > 0
                && out_channels % config.groups == 0,
            "invalid convolution dimensions or groups"
        );
        for i in 0..D {
            ensure!(
                config.kernel_size[i] > 0
                    && config.stride[i] > 0
                    && config.dilation[i] > 0
                    && config.padding[i] >= 0
                    && config.output_padding[i] >= 0
                    && (TRANSPOSED || config.output_padding[i] == 0),
                "invalid lazy convolution geometry at axis {i}"
            );
        }
        Ok(Self {
            parameters: Mutex::new(LazyParameters::new(path, config.bias)?),
            out_channels,
            config,
        })
    }

    pub fn is_initialized(&self) -> Result<bool> {
        Ok(lock(&self.parameters)?.weight.dim() == D + 2)
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        let c = self.config;
        let shape = input.size();
        ensure!(
            (D + 1..=D + 2).contains(&shape.len()),
            "lazy convolution input rank mismatch"
        );
        let unbatched = shape.len() == D + 1;
        let in_channels = shape[usize::from(!unbatched)];
        ensure!(
            in_channels > 0 && in_channels % c.groups == 0,
            "in_channels must be positive and divisible by groups"
        );
        let mut weight_shape = if TRANSPOSED {
            vec![in_channels, self.out_channels / c.groups]
        } else {
            vec![self.out_channels, in_channels / c.groups]
        };
        weight_shape.extend(c.kernel_size);
        let fan_in = weight_shape[1..].iter().try_fold(1i64, |total, &n| {
            total
                .checked_mul(n)
                .ok_or_else(|| anyhow!("convolution fan-in overflow"))
        })?;
        let mut params = lock(&self.parameters)?;
        params.materialize(&weight_shape, self.out_channels, fan_in)?;
        let input = if unbatched {
            input.f_unsqueeze(0)?
        } else {
            input.shallow_clone()
        };
        let out = input.f_convolution(
            &params.weight,
            params.bias.as_ref(),
            &c.stride[..],
            &c.padding[..],
            &c.dilation[..],
            TRANSPOSED,
            &c.output_padding[..],
            c.groups,
        )?;
        Ok(if unbatched {
            out.f_squeeze_dim(0)?
        } else {
            out
        })
    }
}

impl<const D: usize, const TRANSPOSED: bool> nn::Module for LazyConv<D, TRANSPOSED> {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("lazy convolution forward")
    }
}
