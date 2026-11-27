//! Transformer encoder and decoder layers, stacks, and encoder–decoder model.

use anyhow::{Result, ensure};
use tch::{Tensor, nn, no_grad_guard};

use super::activation::{MultiheadAttention, MultiheadAttentionConfig, MultiheadAttentionOptions};
use super::linear::reset_matrix;

#[derive(Debug, Clone, Copy, Default)]
pub enum TransformerActivation {
    #[default]
    Relu,
    Gelu,
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerLayerConfig {
    pub d_model: i64,
    pub nhead: i64,
    pub dim_feedforward: i64,
    pub dropout: f64,
    pub activation: TransformerActivation,
    pub layer_norm_eps: f64,
    pub batch_first: bool,
    pub norm_first: bool,
    pub bias: bool,
}

impl Default for TransformerLayerConfig {
    fn default() -> Self {
        Self {
            d_model: 512,
            nhead: 8,
            dim_feedforward: 2048,
            dropout: 0.1,
            activation: TransformerActivation::Relu,
            layer_norm_eps: 1e-5,
            batch_first: false,
            norm_first: false,
            bias: true,
        }
    }
}

impl TransformerLayerConfig {
    fn attention(self, path: &nn::Path<'_>) -> Result<MultiheadAttention> {
        ensure!(
            self.dim_feedforward > 0,
            "feed-forward dimension must be positive"
        );
        ensure!(
            self.layer_norm_eps.is_finite() && self.layer_norm_eps >= 0.0,
            "invalid layer norm epsilon"
        );
        MultiheadAttention::new(
            path,
            MultiheadAttentionConfig {
                embed_dim: self.d_model,
                num_heads: self.nhead,
                dropout: self.dropout,
                bias: self.bias,
                batch_first: self.batch_first,
                ..Default::default()
            },
        )
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerMask<'a> {
    pub attn_mask: Option<&'a Tensor>,
    pub key_padding_mask: Option<&'a Tensor>,
    pub is_causal: bool,
}

impl<'a> From<TransformerMask<'a>> for MultiheadAttentionOptions<'a> {
    fn from(mask: TransformerMask<'a>) -> Self {
        Self {
            attn_mask: mask.attn_mask,
            key_padding_mask: mask.key_padding_mask,
            is_causal: mask.is_causal,
            need_weights: false,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerDecoderMasks<'a> {
    pub tgt: TransformerMask<'a>,
    pub memory: TransformerMask<'a>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerMasks<'a> {
    pub src: TransformerMask<'a>,
    pub decoder: TransformerDecoderMasks<'a>,
}

#[derive(Debug)]
struct Norm {
    weight: Tensor,
    bias: Option<Tensor>,
    features: i64,
    eps: f64,
}

impl Norm {
    fn new(path: &nn::Path<'_>, config: TransformerLayerConfig) -> Result<Self> {
        Ok(Self {
            weight: path.f_ones("weight", &[config.d_model])?,
            bias: config
                .bias
                .then(|| path.f_zeros("bias", &[config.d_model]))
                .transpose()?,
            features: config.d_model,
            eps: config.layer_norm_eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.f_layer_norm(
            [self.features],
            Some(&self.weight),
            self.bias.as_ref(),
            self.eps,
            true,
        )?)
    }

    fn copy_from(&mut self, source: &Self) -> Result<()> {
        self.weight.f_copy_(&source.weight)?;
        super::copy_optional(&mut self.bias, &source.bias)
    }
}

#[derive(Debug)]
struct FeedForward {
    linear1: nn::Linear,
    linear2: nn::Linear,
    config: TransformerLayerConfig,
}

impl FeedForward {
    fn new(path: &nn::Path<'_>, config: TransformerLayerConfig) -> Self {
        let linear = |name, input, output| {
            let bound = (input as f64).sqrt().recip();
            let init = nn::Init::Uniform {
                lo: -bound,
                up: bound,
            };
            nn::linear(
                path / name,
                input,
                output,
                nn::LinearConfig {
                    ws_init: init,
                    bs_init: Some(init),
                    bias: config.bias,
                },
            )
        };
        Self {
            linear1: linear("linear1", config.d_model, config.dim_feedforward),
            linear2: linear("linear2", config.dim_feedforward, config.d_model),
            config,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let hidden = x.f_linear(&self.linear1.ws, self.linear1.bs.as_ref())?;
        let hidden = match self.config.activation {
            TransformerActivation::Relu => hidden.f_relu()?,
            TransformerActivation::Gelu => hidden.f_gelu("none")?,
        };
        let hidden = hidden.f_dropout(self.config.dropout, train)?;
        Ok(hidden.f_linear(&self.linear2.ws, self.linear2.bs.as_ref())?)
    }

    fn copy_from(&mut self, source: &Self) -> Result<()> {
        super::copy_linear(&mut self.linear1, &source.linear1)?;
        super::copy_linear(&mut self.linear2, &source.linear2)
    }

    fn reset_matrices(&mut self) -> Result<()> {
        reset_matrix(&mut self.linear1.ws)?;
        reset_matrix(&mut self.linear2.ws)
    }
}

fn residual(
    x: &Tensor,
    norm: &Norm,
    config: TransformerLayerConfig,
    train: bool,
    block: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let input = if config.norm_first {
        norm.forward(x)?
    } else {
        x.shallow_clone()
    };
    let result = x.f_add(&block(&input)?.f_dropout(config.dropout, train)?)?;
    if config.norm_first {
        Ok(result)
    } else {
        norm.forward(&result)
    }
}

/// One self-attention and feed-forward encoder layer.
#[derive(Debug)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    feed_forward: FeedForward,
    norm1: Norm,
    norm2: Norm,
    config: TransformerLayerConfig,
}

impl TransformerEncoderLayer {
    pub fn new(path: &nn::Path<'_>, config: TransformerLayerConfig) -> Result<Self> {
        Ok(Self {
            self_attn: config.attention(&(path / "self_attn"))?,
            feed_forward: FeedForward::new(path, config),
            norm1: Norm::new(&(path / "norm1"), config)?,
            norm2: Norm::new(&(path / "norm2"), config)?,
            config,
        })
    }

    pub fn f_forward_masked_t(
        &self,
        src: &Tensor,
        mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let x = residual(src, &self.norm1, self.config, train, |input| {
            Ok(self
                .self_attn
                .f_forward_t(input, input, input, mask.into(), train)?
                .output)
        })?;
        residual(&x, &self.norm2, self.config, train, |input| {
            self.feed_forward.forward(input, train)
        })
    }

    fn copy_from(&mut self, source: &Self) -> Result<()> {
        self.self_attn.copy_from(&source.self_attn)?;
        self.feed_forward.copy_from(&source.feed_forward)?;
        self.norm1.copy_from(&source.norm1)?;
        self.norm2.copy_from(&source.norm2)
    }

    fn reset_matrices(&mut self) -> Result<()> {
        self.self_attn.reset_matrices()?;
        self.feed_forward.reset_matrices()
    }
}

impl nn::ModuleT for TransformerEncoderLayer {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.f_forward_masked_t(xs, Default::default(), train)
            .expect("transformer encoder layer forward")
    }
}

/// One target self-attention, memory cross-attention, and feed-forward layer.
#[derive(Debug)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub multihead_attn: MultiheadAttention,
    feed_forward: FeedForward,
    norms: [Norm; 3],
    config: TransformerLayerConfig,
}

impl TransformerDecoderLayer {
    pub fn new(path: &nn::Path<'_>, config: TransformerLayerConfig) -> Result<Self> {
        Ok(Self {
            self_attn: config.attention(&(path / "self_attn"))?,
            multihead_attn: config.attention(&(path / "multihead_attn"))?,
            feed_forward: FeedForward::new(path, config),
            norms: [
                Norm::new(&(path / "norm1"), config)?,
                Norm::new(&(path / "norm2"), config)?,
                Norm::new(&(path / "norm3"), config)?,
            ],
            config,
        })
    }

    pub fn f_forward_t(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        masks: TransformerDecoderMasks<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let x = residual(tgt, &self.norms[0], self.config, train, |input| {
            Ok(self
                .self_attn
                .f_forward_t(input, input, input, masks.tgt.into(), train)?
                .output)
        })?;
        let x = residual(&x, &self.norms[1], self.config, train, |input| {
            Ok(self
                .multihead_attn
                .f_forward_t(input, memory, memory, masks.memory.into(), train)?
                .output)
        })?;
        residual(&x, &self.norms[2], self.config, train, |input| {
            self.feed_forward.forward(input, train)
        })
    }

    fn copy_from(&mut self, source: &Self) -> Result<()> {
        self.self_attn.copy_from(&source.self_attn)?;
        self.multihead_attn.copy_from(&source.multihead_attn)?;
        self.feed_forward.copy_from(&source.feed_forward)?;
        for (target, source) in self.norms.iter_mut().zip(&source.norms) {
            target.copy_from(source)?;
        }
        Ok(())
    }

    fn reset_matrices(&mut self) -> Result<()> {
        self.self_attn.reset_matrices()?;
        self.multihead_attn.reset_matrices()?;
        self.feed_forward.reset_matrices()
    }
}

#[derive(Debug)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    norm: Option<Norm>,
}

impl TransformerEncoder {
    pub fn new(
        path: &nn::Path<'_>,
        config: TransformerLayerConfig,
        num_layers: usize,
        final_norm: bool,
    ) -> Result<Self> {
        ensure!(
            num_layers > 0,
            "transformer encoder requires at least one layer"
        );
        let mut layers = Vec::with_capacity(num_layers);
        for index in 0..num_layers {
            let mut layer = TransformerEncoderLayer::new(&(path / "layers" / index), config)?;
            if let Some(first) = layers.first() {
                let _guard = no_grad_guard();
                layer.copy_from(first)?;
            }
            layers.push(layer);
        }
        let norm = final_norm
            .then(|| Norm::new(&(path / "norm"), config))
            .transpose()?;
        Ok(Self { layers, norm })
    }

    pub fn f_forward_masked_t(
        &self,
        src: &Tensor,
        mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let mut x = src.shallow_clone();
        for layer in &self.layers {
            x = layer.f_forward_masked_t(&x, mask, train)?;
        }
        if let Some(norm) = &self.norm {
            x = norm.forward(&x)?;
        }
        Ok(x)
    }
}

impl nn::ModuleT for TransformerEncoder {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.f_forward_masked_t(xs, Default::default(), train)
            .expect("transformer encoder forward")
    }
}

#[derive(Debug)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    norm: Option<Norm>,
}

impl TransformerDecoder {
    pub fn new(
        path: &nn::Path<'_>,
        config: TransformerLayerConfig,
        num_layers: usize,
        final_norm: bool,
    ) -> Result<Self> {
        ensure!(
            num_layers > 0,
            "transformer decoder requires at least one layer"
        );
        let mut layers = Vec::with_capacity(num_layers);
        for index in 0..num_layers {
            let mut layer = TransformerDecoderLayer::new(&(path / "layers" / index), config)?;
            if let Some(first) = layers.first() {
                let _guard = no_grad_guard();
                layer.copy_from(first)?;
            }
            layers.push(layer);
        }
        let norm = final_norm
            .then(|| Norm::new(&(path / "norm"), config))
            .transpose()?;
        Ok(Self { layers, norm })
    }

    pub fn f_forward_t(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        masks: TransformerDecoderMasks<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let mut x = tgt.shallow_clone();
        for layer in &self.layers {
            x = layer.f_forward_t(&x, memory, masks, train)?;
        }
        if let Some(norm) = &self.norm {
            x = norm.forward(&x)?;
        }
        Ok(x)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerConfig {
    pub layer: TransformerLayerConfig,
    pub num_encoder_layers: usize,
    pub num_decoder_layers: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            layer: Default::default(),
            num_encoder_layers: 6,
            num_decoder_layers: 6,
        }
    }
}

#[derive(Debug)]
pub struct Transformer {
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
}

impl Transformer {
    pub fn new(path: &nn::Path<'_>, config: TransformerConfig) -> Result<Self> {
        let mut encoder = TransformerEncoder::new(
            &(path / "encoder"),
            config.layer,
            config.num_encoder_layers,
            true,
        )?;
        let mut decoder = TransformerDecoder::new(
            &(path / "decoder"),
            config.layer,
            config.num_decoder_layers,
            true,
        )?;
        let _guard = no_grad_guard();
        for layer in &mut encoder.layers {
            layer.reset_matrices()?;
        }
        for layer in &mut decoder.layers {
            layer.reset_matrices()?;
        }
        Ok(Self { encoder, decoder })
    }

    /// Encodes `src` and decodes `tgt` against the resulting memory.
    /// Set the memory padding mask separately when padding must be hidden
    /// from decoder cross-attention.
    pub fn f_forward_t(
        &self,
        src: &Tensor,
        tgt: &Tensor,
        masks: TransformerMasks<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let memory = self.encoder.f_forward_masked_t(src, masks.src, train)?;
        self.decoder.f_forward_t(tgt, &memory, masks.decoder, train)
    }
}

/// Builds a square additive causal mask with zeros on and below the diagonal.
pub fn generate_square_subsequent_mask(
    size: i64,
    options: (tch::Kind, tch::Device),
) -> Result<Tensor> {
    ensure!(size >= 0, "mask size must be non-negative");
    Ok(Tensor::f_full([size, size], f64::NEG_INFINITY, options)?.f_triu(1)?)
}
