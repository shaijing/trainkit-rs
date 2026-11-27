//! Spatial interpolation modules.

use anyhow::{Result, bail, ensure};
use tch::{Tensor, nn};

#[derive(Debug, Clone)]
pub enum UpsampleSize {
    Size(Vec<i64>),
    /// One scale for all spatial axes, or one scale per axis.
    ScaleFactor(Vec<f64>),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UpsampleMode {
    #[default]
    Nearest,
    NearestExact,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
    Area,
}

#[derive(Debug, Clone)]
pub struct Upsample {
    pub size: UpsampleSize,
    pub mode: UpsampleMode,
    pub align_corners: bool,
    /// Derive the interpolation scales from the rounded output size.
    pub recompute_scale_factor: bool,
}

impl Upsample {
    pub fn new(size: UpsampleSize, mode: UpsampleMode) -> Self {
        Self {
            size,
            mode,
            align_corners: false,
            recompute_scale_factor: false,
        }
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        let shape = input.size();
        ensure!(
            (3..=5).contains(&shape.len()),
            "upsampling requires [N,C,*spatial] input"
        );
        let spatial = &shape[2..];
        let dims = spatial.len();
        ensure!(
            !self.align_corners
                || matches!(
                    self.mode,
                    UpsampleMode::Linear
                        | UpsampleMode::Bilinear
                        | UpsampleMode::Bicubic
                        | UpsampleMode::Trilinear
                ),
            "align_corners requires a linear interpolation mode"
        );

        let mut scales = [None; 3];
        let sizes = match &self.size {
            UpsampleSize::Size(sizes) => {
                ensure!(
                    !self.recompute_scale_factor,
                    "recompute_scale_factor requires scale factors"
                );
                ensure!(sizes.len() == dims, "upsampling size rank mismatch");
                sizes.clone()
            }
            UpsampleSize::ScaleFactor(factors) => {
                ensure!(
                    factors.len() == 1 || factors.len() == dims,
                    "upsampling scale rank mismatch"
                );
                let mut sizes = Vec::with_capacity(dims);
                for (axis, &length) in spatial.iter().enumerate() {
                    let scale = factors[if factors.len() == 1 { 0 } else { axis }];
                    let scaled = (length as f64 * scale).floor();
                    ensure!(
                        scale.is_finite() && scale > 0.0 && scaled < i64::MAX as f64,
                        "invalid upsampling scale"
                    );
                    sizes.push(scaled as i64);
                    if !self.recompute_scale_factor && self.mode != UpsampleMode::Area {
                        scales[axis] = Some(scale);
                    }
                }
                sizes
            }
        };
        ensure!(
            sizes.iter().all(|&s| s > 0),
            "upsampling output dimensions must be positive"
        );
        let size = sizes.as_slice();
        let [x, y, z] = scales;
        let align = self.align_corners;
        Ok(match (self.mode, dims) {
            (UpsampleMode::Nearest, 1) => input.f_upsample_nearest1d(size, x)?,
            (UpsampleMode::Nearest, 2) => input.f_upsample_nearest2d(size, x, y)?,
            (UpsampleMode::Nearest, 3) => input.f_upsample_nearest3d(size, x, y, z)?,
            (UpsampleMode::NearestExact, 1) => {
                input.f_internal_upsample_nearest_exact1d(size, x)?
            }
            (UpsampleMode::NearestExact, 2) => {
                input.f_internal_upsample_nearest_exact2d(size, x, y)?
            }
            (UpsampleMode::NearestExact, 3) => {
                input.f_internal_upsample_nearest_exact3d(size, x, y, z)?
            }
            (UpsampleMode::Linear, 1) => input.f_upsample_linear1d(size, align, x)?,
            (UpsampleMode::Bilinear, 2) => input.f_upsample_bilinear2d(size, align, x, y)?,
            (UpsampleMode::Bicubic, 2) => input.f_upsample_bicubic2d(size, align, x, y)?,
            (UpsampleMode::Trilinear, 3) => input.f_upsample_trilinear3d(size, align, x, y, z)?,
            (UpsampleMode::Area, 1) => input.f_adaptive_avg_pool1d(size)?,
            (UpsampleMode::Area, 2) => input.f_adaptive_avg_pool2d(size)?,
            (UpsampleMode::Area, 3) => input.f_adaptive_avg_pool3d(size)?,
            _ => bail!(
                "upsampling mode {:?} does not accept {dims} spatial dimensions",
                self.mode
            ),
        })
    }
}

impl nn::Module for Upsample {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("upsampling forward")
    }
}

macro_rules! upsampling_2d {
    ($name:ident, $mode:ident, $align:expr) => {
        #[derive(Debug, Clone)]
        pub struct $name(pub UpsampleSize);

        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                assert_eq!(xs.dim(), 4, "2-D upsampling requires NCHW input");
                Upsample {
                    size: self.0.clone(),
                    mode: UpsampleMode::$mode,
                    align_corners: $align,
                    recompute_scale_factor: false,
                }
                .forward(xs)
            }
        }
    };
}
upsampling_2d!(UpsamplingNearest2d, Nearest, false);
upsampling_2d!(UpsamplingBilinear2d, Bilinear, true);
