//! Activation modules and multi-head attention.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor, nn};

use super::super::attention::{SdpaOptions, scaled_dot_product_attention};
use super::linear::{reset_matrix, xavier};

macro_rules! activation {
    ($($name:ident => $method:ident),+ $(,)?) => { $(
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $name;

        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                xs.$method()
            }
        }
    )+ };
}

activation! {
    Relu => relu, Sigmoid => sigmoid, Tanh => tanh, Silu => silu,
    Mish => mish, Hardswish => hardswish, Hardsigmoid => hardsigmoid,
    LogSigmoid => log_sigmoid, Selu => selu,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Relu6;
impl nn::Module for Relu6 {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.clamp(0.0, 6.0)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Gelu {
    pub approximate: bool,
}
impl nn::Module for Gelu {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.gelu(if self.approximate { "tanh" } else { "none" })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Glu {
    pub dim: i64,
}
impl Default for Glu {
    fn default() -> Self {
        Self { dim: -1 }
    }
}
impl nn::Module for Glu {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.glu(self.dim)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Softmax {
    pub dim: i64,
}
impl nn::Module for Softmax {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.softmax(self.dim, None)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LogSoftmax {
    pub dim: i64,
}
impl nn::Module for LogSoftmax {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.log_softmax(self.dim, None)
    }
}

#[derive(Debug)]
pub struct PRelu {
    pub weight: Tensor,
}

impl PRelu {
    pub fn new(path: &nn::Path<'_>, num_parameters: i64, init: f64) -> Result<Self> {
        ensure!(
            num_parameters > 0 && init.is_finite(),
            "invalid PReLU configuration"
        );
        Ok(Self {
            weight: path.f_var("weight", &[num_parameters], nn::Init::Const(init))?,
        })
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(input.f_prelu(&self.weight)?)
    }
}

impl nn::Module for PRelu {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.f_forward(xs).expect("PReLU forward")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MultiheadAttentionConfig {
    pub embed_dim: i64,
    pub num_heads: i64,
    pub dropout: f64,
    pub bias: bool,
    pub add_bias_kv: bool,
    pub add_zero_attn: bool,
    pub kdim: Option<i64>,
    pub vdim: Option<i64>,
    pub batch_first: bool,
}

impl Default for MultiheadAttentionConfig {
    fn default() -> Self {
        Self {
            embed_dim: 512,
            num_heads: 8,
            dropout: 0.0,
            bias: true,
            add_bias_kv: false,
            add_zero_attn: false,
            kdim: None,
            vdim: None,
            batch_first: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MultiheadAttentionOptions<'a> {
    /// Boolean true blocks an attention position. Floating-point masks are additive.
    pub attn_mask: Option<&'a Tensor>,
    /// Boolean true ignores a key. Floating-point masks are additive.
    pub key_padding_mask: Option<&'a Tensor>,
    /// Apply an upper-triangular causal mask in addition to explicit masks.
    pub is_causal: bool,
    pub need_weights: bool,
    pub average_attn_weights: bool,
}

impl Default for MultiheadAttentionOptions<'_> {
    fn default() -> Self {
        Self {
            attn_mask: None,
            key_padding_mask: None,
            is_causal: false,
            need_weights: true,
            average_attn_weights: true,
        }
    }
}

#[derive(Debug)]
pub struct MultiheadAttentionOutput {
    pub output: Tensor,
    pub weights: Option<Tensor>,
}

#[derive(Debug)]
enum Projections {
    Packed(Tensor),
    Separate([Tensor; 3]),
}

/// Trainable multi-head attention with self-attention and cross-attention.
#[derive(Debug)]
pub struct MultiheadAttention {
    config: MultiheadAttentionConfig,
    projections: Projections,
    pub in_proj_bias: Option<Tensor>,
    pub out_proj: nn::Linear,
    bias_kv: Option<[Tensor; 2]>,
}

impl MultiheadAttention {
    pub fn new(path: &nn::Path<'_>, config: MultiheadAttentionConfig) -> Result<Self> {
        let embed = config.embed_dim;
        let kdim = config.kdim.unwrap_or(embed);
        let vdim = config.vdim.unwrap_or(embed);
        ensure!(
            embed > 0
                && config.num_heads > 0
                && embed % config.num_heads == 0
                && kdim > 0
                && vdim > 0,
            "attention dimensions must be positive and embed_dim divisible by num_heads"
        );
        ensure!(
            (0.0..=1.0).contains(&config.dropout),
            "invalid attention dropout"
        );
        let packed_dim = embed
            .checked_mul(3)
            .ok_or_else(|| anyhow::anyhow!("attention dimension overflow"))?;
        let projections = if embed == kdim && embed == vdim {
            Projections::Packed(path.f_var(
                "in_proj_weight",
                &[packed_dim, embed],
                xavier(embed, packed_dim),
            )?)
        } else {
            Projections::Separate([
                path.f_var("q_proj_weight", &[embed, embed], xavier(embed, embed))?,
                path.f_var("k_proj_weight", &[embed, kdim], xavier(kdim, embed))?,
                path.f_var("v_proj_weight", &[embed, vdim], xavier(vdim, embed))?,
            ])
        };
        let in_proj_bias = config
            .bias
            .then(|| path.f_var("in_proj_bias", &[packed_dim], nn::Init::Const(0.0)))
            .transpose()?;
        let bound = (embed as f64).sqrt().recip();
        let out_proj = nn::linear(
            path / "out_proj",
            embed,
            embed,
            nn::LinearConfig {
                ws_init: nn::Init::Uniform {
                    lo: -bound,
                    up: bound,
                },
                bs_init: Some(nn::Init::Const(0.0)),
                bias: config.bias,
            },
        );
        let bias_kv = if config.add_bias_kv {
            let init = nn::Init::Randn {
                mean: 0.0,
                stdev: bound,
            };
            Some([
                path.f_var("bias_k", &[1, 1, embed], init)?,
                path.f_var("bias_v", &[1, 1, embed], init)?,
            ])
        } else {
            None
        };
        Ok(Self {
            config,
            projections,
            in_proj_bias,
            out_proj,
            bias_kv,
        })
    }

    /// Forward supports unbatched `[L,E]` and batched `[L,N,E]` or
    /// `[N,L,E]` inputs, depending on `batch_first`.
    pub fn f_forward_t(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        options: MultiheadAttentionOptions<'_>,
        train: bool,
    ) -> Result<MultiheadAttentionOutput> {
        let config = self.config;
        let rank = query.dim();
        ensure!(
            (2..=3).contains(&rank) && key.dim() == rank && value.dim() == rank,
            "attention Q/K/V must all be rank 2 or rank 3"
        );
        let as_batch_first = |x: &Tensor| -> Result<Tensor> {
            Ok(match (rank, config.batch_first) {
                (2, _) => x.f_unsqueeze(0)?,
                (_, false) => x.f_transpose(0, 1)?,
                _ => x.shallow_clone(),
            })
        };
        let q = as_batch_first(query)?;
        let k = as_batch_first(key)?;
        let v = as_batch_first(value)?;
        let (batch, target, qe) = q.size3()?;
        let (kb, source, ke) = k.size3()?;
        let (vb, vs, ve) = v.size3()?;
        let embed = config.embed_dim;
        ensure!(
            kb == batch
                && vb == batch
                && vs == source
                && qe == embed
                && ke == config.kdim.unwrap_or(embed)
                && ve == config.vdim.unwrap_or(embed),
            "attention Q/K/V shape does not match the configured dimensions"
        );

        let project = |x: &Tensor, index: usize| -> Result<Tensor> {
            let offset = index as i64 * embed;
            let weight = match &self.projections {
                Projections::Packed(weight) => weight.f_narrow(0, offset, embed)?,
                Projections::Separate(weights) => weights[index].shallow_clone(),
            };
            let bias = self
                .in_proj_bias
                .as_ref()
                .map(|b| b.f_narrow(0, offset, embed))
                .transpose()?;
            Ok(x.f_linear(&weight, bias.as_ref())?)
        };
        let q = project(&q, 0)?;
        let mask_options = MultiheadAttentionOptions {
            need_weights: options.need_weights || config.add_bias_kv || config.add_zero_attn,
            ..options
        };
        let mut mask = attention_mask(
            &q,
            batch,
            target,
            source,
            config.num_heads,
            rank == 2,
            mask_options,
        )?;
        let mut extra = 0;
        let mut k = project(&k, 1)?;
        let mut v = project(&v, 2)?;
        if let Some([bias_k, bias_v]) = &self.bias_kv {
            k = Tensor::f_cat(&[k, bias_k.f_expand([batch, 1, embed], false)?], 1)?;
            v = Tensor::f_cat(&[v, bias_v.f_expand([batch, 1, embed], false)?], 1)?;
            extra += 1;
        }
        if config.add_zero_attn {
            k = Tensor::f_cat(
                &[
                    &k,
                    &Tensor::f_zeros([batch, 1, embed], (k.f_kind()?, k.device()))?,
                ],
                1,
            )?;
            v = Tensor::f_cat(
                &[
                    &v,
                    &Tensor::f_zeros([batch, 1, embed], (v.f_kind()?, v.device()))?,
                ],
                1,
            )?;
            extra += 1;
        }
        if extra != 0
            && let Some(mask) = &mut mask
        {
            *mask = mask.f_pad([0, extra], "constant", 0.0)?;
        }

        let heads = config.num_heads;
        let width = embed / heads;
        let split = |x: Tensor, len| -> Result<Tensor> {
            Ok(x.f_reshape([batch, len, heads, width])?.f_transpose(1, 2)?)
        };
        let (q, k, v) = (
            split(q, target)?,
            split(k, source + extra)?,
            split(v, source + extra)?,
        );
        let dropout = if train { config.dropout } else { 0.0 };
        let causal = options.is_causal && mask.is_none();
        let (output, weights) = if options.need_weights {
            let mut scores = q
                .f_mul_scalar((width as f64).sqrt().recip())?
                .f_matmul(&k.f_transpose(-2, -1)?)?;
            if let Some(mask) = &mask {
                scores = scores.f_add(mask)?;
            }
            let weights = scores.f_softmax(-1, None)?.f_dropout(dropout, train)?;
            let output = weights.f_matmul(&v)?;
            let mut weights = if options.average_attn_weights {
                weights.f_mean_dim(&[1i64][..], false, None)?
            } else {
                weights
            };
            if rank == 2 {
                weights = weights.f_squeeze_dim(0)?;
            }
            (output, Some(weights))
        } else {
            (
                scaled_dot_product_attention(
                    &q,
                    &k,
                    &v,
                    SdpaOptions {
                        mask: mask.as_ref(),
                        dropout_p: dropout,
                        causal,
                        ..Default::default()
                    },
                )?,
                None,
            )
        };

        let output = output
            .f_transpose(1, 2)?
            .f_reshape([batch, target, embed])?
            .f_linear(&self.out_proj.ws, self.out_proj.bs.as_ref())?;
        let output = match (rank, config.batch_first) {
            (2, _) => output.f_squeeze_dim(0)?,
            (_, false) => output.f_transpose(0, 1)?,
            _ => output,
        };
        Ok(MultiheadAttentionOutput { output, weights })
    }

    /// Runs the packed Q/K/V projection as one linear operation, for model
    /// paths that supply their own attention kernel.
    pub(crate) fn f_project_packed(&self, input: &Tensor) -> Result<Tensor> {
        let Projections::Packed(weight) = &self.projections else {
            anyhow::bail!("attention uses separate Q/K/V projections");
        };
        Ok(input.f_linear(weight, self.in_proj_bias.as_ref())?)
    }

    pub(super) fn reset_matrices(&mut self) -> Result<()> {
        match &mut self.projections {
            Projections::Packed(weight) => reset_matrix(weight)?,
            Projections::Separate(weights) => {
                for weight in weights {
                    reset_matrix(weight)?;
                }
            }
        }
        reset_matrix(&mut self.out_proj.ws)
    }

    pub(super) fn copy_from(&mut self, source: &Self) -> Result<()> {
        match (&mut self.projections, &source.projections) {
            (Projections::Packed(a), Projections::Packed(b)) => a.f_copy_(b)?,
            (Projections::Separate(a), Projections::Separate(b)) => {
                for (a, b) in a.iter_mut().zip(b) {
                    a.f_copy_(b)?;
                }
            }
            _ => unreachable!("attention projection layout differs"),
        }
        super::copy_optional(&mut self.in_proj_bias, &source.in_proj_bias)?;
        super::copy_linear(&mut self.out_proj, &source.out_proj)?;
        if let (Some(a), Some(b)) = (&mut self.bias_kv, &source.bias_kv) {
            for (a, b) in a.iter_mut().zip(b) {
                a.f_copy_(b)?;
            }
        }
        Ok(())
    }
}

fn attention_mask(
    q: &Tensor,
    batch: i64,
    target: i64,
    source: i64,
    heads: i64,
    unbatched: bool,
    options: MultiheadAttentionOptions<'_>,
) -> Result<Option<Tensor>> {
    let kind = q.f_kind()?;
    let device = q.device();
    let additive = |mask: &Tensor| -> Result<Tensor> {
        ensure!(
            mask.device() == device,
            "attention mask must be on the input device"
        );
        if mask.f_kind()? == Kind::Bool {
            Ok(Tensor::f_zeros(mask.size(), (kind, device))?
                .f_masked_fill(mask, f64::NEG_INFINITY)?)
        } else {
            ensure!(
                mask.f_is_floating_point()?,
                "attention mask must be boolean or floating point"
            );
            Ok(mask.f_to_kind(kind)?)
        }
    };
    let mut mask = if let Some(mask) = options.attn_mask {
        let batch_heads = batch
            .checked_mul(heads)
            .ok_or_else(|| anyhow::anyhow!("attention batch size overflow"))?;
        let shape = mask.size();
        let mask = additive(mask)?;
        match shape.as_slice() {
            [l, s] if *l == target && *s == source => Some(mask.f_reshape([1, 1, target, source])?),
            [nh, l, s] if *nh == batch_heads && *l == target && *s == source => {
                Some(mask.f_reshape([batch, heads, target, source])?)
            }
            _ => anyhow::bail!("attention mask must be [L,S] or [N*heads,L,S]"),
        }
    } else {
        None
    };
    if let Some(padding) = options.key_padding_mask {
        let expected = if unbatched {
            vec![source]
        } else {
            vec![batch, source]
        };
        ensure!(
            padding.size() == expected,
            "key padding mask shape mismatch"
        );
        let padding = additive(padding)?.f_reshape([batch, 1, 1, source])?;
        mask = Some(match mask {
            Some(mask) => mask.f_add(&padding)?,
            None => padding,
        });
    }
    if options.is_causal && (mask.is_some() || options.need_weights) {
        let causal = Tensor::f_ones([target, source], (Kind::Bool, device))?.f_triu(1)?;
        let causal = additive(&causal)?;
        mask = Some(match mask {
            Some(mask) => mask.f_add(&causal)?,
            None => causal,
        });
    }
    Ok(mask)
}

#[repr(u8)]
enum ConfiguredActivation {
    LeakyRelu,
    Elu,
    Celu,
    Softplus,
    Hardtanh,
}

unsafe extern "C" {
    fn trainkit_configured_activation(
        op: ConfiguredActivation,
        input: *const std::ffi::c_void,
        first: f64,
        second: f64,
        output: *mut std::ffi::c_void,
    ) -> *const std::ffi::c_char;
}

fn configured_activation(
    op: ConfiguredActivation,
    xs: &Tensor,
    first: f64,
    second: f64,
) -> Result<Tensor> {
    let mut output = Tensor::new();
    let error = unsafe {
        trainkit_configured_activation(
            op,
            xs.as_ptr().cast(),
            first,
            second,
            output.as_mut_ptr().cast(),
        )
    };
    if !error.is_null() {
        anyhow::bail!(
            "LibTorch activation: {}",
            unsafe { std::ffi::CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(output)
}

macro_rules! configured {
    (@second $self:ident, $fallback:expr, $second:ident) => { $self.$second };
    (@second $self:ident, $fallback:expr) => { $fallback };
    ($name:ident { $first:ident = $default:expr $(, $second:ident = $other:expr)? }, $fallback:expr) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub $first: f64,
            $(pub $second: f64,)?
        }

        impl Default for $name {
            fn default() -> Self { Self { $first: $default, $($second: $other,)? } }
        }

        impl $name {
            pub fn f_forward(&self, xs: &Tensor) -> Result<Tensor> {
                configured_activation(ConfiguredActivation::$name, xs, self.$first, configured!(@second self, $fallback $(, $second)?))
            }
        }

        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                self.f_forward(xs).expect(concat!(stringify!($name), " forward"))
            }
        }
    };
}
configured!(LeakyRelu { negative_slope = 0.01 }, 0.0);
configured!(Elu { alpha = 1.0 }, 0.0);
configured!(Celu { alpha = 1.0 }, 0.0);
configured!(Softplus { beta = 1.0, threshold = 20.0 }, 0.0);
configured!(Hardtanh { min_val = -1.0, max_val = 1.0 }, 0.0);
