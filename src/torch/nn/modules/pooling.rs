//! Spatial pooling modules with PyTorch-style configuration.

use anyhow::Result;
use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct AvgPoolConfig<const D: usize> {
    pub kernel_size: [i64; D],
    pub stride: Option<[i64; D]>,
    pub padding: [i64; D],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

impl<const D: usize> AvgPoolConfig<D> {
    pub fn new(kernel_size: [i64; D]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0; D],
            ceil_mode: false,
            count_include_pad: true,
        }
    }
}

macro_rules! avg_pool {
    ($name:ident, $dim:literal, $method:ident $(, $field:ident)?) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub config: AvgPoolConfig<$dim>,
            $(pub $field: Option<i64>,)?
        }

        impl $name {
            pub fn new(kernel_size: [i64; $dim]) -> Self {
                Self { config: AvgPoolConfig::new(kernel_size), $($field: None,)? }
            }

            pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
                let c = self.config;
                Ok(input.$method(c.kernel_size, c.stride.unwrap_or(c.kernel_size), c.padding,
                    c.ceil_mode, c.count_include_pad $(, self.$field)?)?)
            }
        }

        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                self.f_forward(xs).expect("average pooling forward")
            }
        }
    };
}
avg_pool!(AvgPool1d, 1, f_avg_pool1d);
avg_pool!(AvgPool2d, 2, f_avg_pool2d, divisor_override);
avg_pool!(AvgPool3d, 3, f_avg_pool3d, divisor_override);

#[derive(Debug, Clone, Copy)]
pub struct MaxPoolConfig<const D: usize> {
    pub kernel_size: [i64; D],
    pub stride: Option<[i64; D]>,
    pub padding: [i64; D],
    pub dilation: [i64; D],
    pub ceil_mode: bool,
}

impl<const D: usize> MaxPoolConfig<D> {
    pub fn new(kernel_size: [i64; D]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0; D],
            dilation: [1; D],
            ceil_mode: false,
        }
    }
}

macro_rules! max_pool {
    ($($name:ident, $dim:literal, $method:ident, $with_indices:ident);+ $(;)?) => { $(
        #[derive(Debug, Clone, Copy)]
        pub struct $name { pub config: MaxPoolConfig<$dim> }

        impl $name {
            pub fn new(kernel_size: [i64; $dim]) -> Self {
                Self { config: MaxPoolConfig::new(kernel_size) }
            }

            pub fn f_forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
                let c = self.config;
                Ok(input.$with_indices(c.kernel_size, c.stride.unwrap_or(c.kernel_size), c.padding, c.dilation, c.ceil_mode)?)
            }
        }

        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                let c = self.config;
                xs.$method(c.kernel_size, c.stride.unwrap_or(c.kernel_size), c.padding, c.dilation, c.ceil_mode)
            }
        }
    )+ };
}

max_pool! {
    MaxPool1d, 1, max_pool1d, f_max_pool1d_with_indices;
    MaxPool2d, 2, max_pool2d, f_max_pool2d_with_indices;
    MaxPool3d, 3, max_pool3d, f_max_pool3d_with_indices;
}

macro_rules! adaptive_pool {
    ($($avg:ident, $max:ident, $dim:literal, $avg_method:ident, $max_method:ident);+ $(;)?) => { $(
        #[derive(Debug, Clone, Copy)]
        pub struct $avg { pub output_size: [Option<i64>; $dim] }
        #[derive(Debug, Clone, Copy)]
        pub struct $max { pub output_size: [Option<i64>; $dim] }
        impl $avg {
            pub fn new(output_size: [i64; $dim]) -> Self {
                Self { output_size: output_size.map(Some) }
            }
        }
        impl $max {
            pub fn new(output_size: [i64; $dim]) -> Self {
                Self { output_size: output_size.map(Some) }
            }

            pub fn f_forward_with_indices(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
                let size = adaptive_size(input, self.output_size)?;
                Ok(input.$max_method(size)?)
            }
        }
        impl nn::Module for $avg {
            fn forward(&self, xs: &Tensor) -> Tensor {
                xs.$avg_method(adaptive_size(xs, self.output_size).expect("adaptive pooling input shape"))
            }
        }
        impl nn::Module for $max {
            fn forward(&self, xs: &Tensor) -> Tensor {
                self.f_forward_with_indices(xs).expect("adaptive max pooling forward").0
            }
        }
    )+ };
}

fn adaptive_size<const D: usize>(input: &Tensor, configured: [Option<i64>; D]) -> Result<[i64; D]> {
    let shape = input.size();
    anyhow::ensure!(
        shape.len() > D,
        "adaptive pooling input has too few dimensions"
    );
    Ok(std::array::from_fn(|dim| {
        configured[dim].unwrap_or(shape[shape.len() - D + dim])
    }))
}

adaptive_pool! {
    AdaptiveAvgPool1d, AdaptiveMaxPool1d, 1, adaptive_avg_pool1d, f_adaptive_max_pool1d;
    AdaptiveAvgPool2d, AdaptiveMaxPool2d, 2, adaptive_avg_pool2d, f_adaptive_max_pool2d;
    AdaptiveAvgPool3d, AdaptiveMaxPool3d, 3, adaptive_avg_pool3d, f_adaptive_max_pool3d;
}
