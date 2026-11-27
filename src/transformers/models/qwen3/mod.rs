//! Dense Qwen3 with grouped-query attention, Q/K norm, and rotary positions.

mod config;
mod heads;
mod registration;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor, nn, no_grad_guard};

use crate::{
    torch::nn::attention::{SdpaOptions, scaled_dot_product_attention},
    transformers::{
        generation::{CachedCausalLmOutput, KvCache, LayerKv},
        loss::causal_lm_loss,
        models::auto::{
            BaseModel, BaseModelOutput, CausalLanguageModel, CausalLmInputs, CausalLmOutput,
            ModelConfig, ModelInputs, checkpoint::load_safetensors,
        },
    },
};

pub use config::{AttentionType, EosTokenIds, Qwen3Config, RopeParameters};
pub use heads::{
    Qwen3ForQuestionAnswering, Qwen3ForSequenceClassification, Qwen3ForTokenClassification,
};
pub use registration::REGISTRATION;

fn linear(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    bias: bool,
    cfg: &Qwen3Config,
) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: nn::Init::Randn {
                mean: 0.0,
                stdev: cfg.initializer_range,
            },
            bs_init: Some(nn::Init::Const(0.0)),
            bias,
        },
    )
}

fn project(input: &Tensor, layer: &nn::Linear) -> Result<Tensor> {
    Ok(input.f_linear(&layer.ws, layer.bs.as_ref())?)
}

#[derive(Debug)]
struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(path: nn::Path<'_>, dim: i64, eps: f64) -> Self {
        Self {
            weight: path.ones("weight", &[dim]),
            eps,
        }
    }

    fn forward(&self, hidden: &Tensor) -> Result<Tensor> {
        let input = hidden.f_to_kind(Kind::Float)?;
        let scale = input
            .f_square()?
            .f_mean_dim(&[-1i64][..], true, None)?
            .f_add_scalar(self.eps)?
            .f_rsqrt()?;
        Ok(self
            .weight
            .f_mul(&input.f_mul(&scale)?.f_to_kind(hidden.f_kind()?)?)?)
    }
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    fn new(positions: &Tensor, kind: Kind, cfg: &Qwen3Config) -> Result<Self> {
        let (theta, factor) = cfg.rope()?;
        let dim = cfg.head_width();
        let exponent = Tensor::f_arange_start_step(0, dim, 2, (Kind::Float, positions.device()))?
            .f_div_scalar(dim)?;
        let inv_freq = Tensor::f_pow_scalar(theta, &exponent)?
            .f_reciprocal()?
            .f_div_scalar(factor)?;
        let freq = positions
            .f_unsqueeze(-1)?
            .f_to_kind(Kind::Float)?
            .f_mul(&inv_freq)?;
        let angles = Tensor::f_cat(&[&freq, &freq], -1)?;
        Ok(Self {
            cos: angles.f_cos()?.f_to_kind(kind)?.f_unsqueeze(2)?,
            sin: angles.f_sin()?.f_to_kind(kind)?.f_unsqueeze(2)?,
        })
    }

    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let half = x.size4()?.3 / 2;
        let rotated = Tensor::f_cat(
            &[
                x.f_narrow(-1, half, half)?.f_neg()?,
                x.f_narrow(-1, 0, half)?,
            ],
            -1,
        )?;
        Ok(x.f_mul(&self.cos)?.f_add(&rotated.f_mul(&self.sin)?)?)
    }
}

#[derive(Debug)]
struct Attention {
    q: nn::Linear,
    k: nn::Linear,
    v: nn::Linear,
    out: nn::Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    dropout: f64,
    sliding: bool,
}

struct AttentionMasks {
    offset: i64,
    full: Option<Tensor>,
    sliding: Option<Tensor>,
}

impl Attention {
    fn new(path: &nn::Path<'_>, cfg: &Qwen3Config, sliding: bool) -> Self {
        let dim = cfg.hidden_size;
        let head_dim = cfg.head_width();
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.kv_heads();
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        Self {
            q: linear(path / "q_proj", dim, q_width, cfg.attention_bias, cfg),
            k: linear(path / "k_proj", dim, kv_width, cfg.attention_bias, cfg),
            v: linear(path / "v_proj", dim, kv_width, cfg.attention_bias, cfg),
            out: linear(path / "o_proj", q_width, dim, cfg.attention_bias, cfg),
            q_norm: RmsNorm::new(path / "q_norm", head_dim, cfg.rms_norm_eps),
            k_norm: RmsNorm::new(path / "k_norm", head_dim, cfg.rms_norm_eps),
            heads,
            kv_heads,
            head_dim,
            dropout: cfg.attention_dropout,
            sliding,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        rotary: &Rotary,
        masks: &AttentionMasks,
        train: bool,
        past: Option<&LayerKv>,
        present: Option<&mut Vec<LayerKv>>,
    ) -> Result<Tensor> {
        let (batch, seq, _) = x.size3()?;
        let split = |layer, heads| -> Result<_> {
            Ok(project(x, layer)?.f_reshape([batch, seq, heads, self.head_dim])?)
        };
        let query = rotary.apply(&self.q_norm.forward(&split(&self.q, self.heads)?)?)?;
        let mut key = rotary.apply(&self.k_norm.forward(&split(&self.k, self.kv_heads)?)?)?;
        let mut value = split(&self.v, self.kv_heads)?;
        if let Some(past) = past {
            let shape = [batch, masks.offset, self.kv_heads, self.head_dim];
            for (saved, current) in [(&past.key, &key), (&past.value, &value)] {
                ensure!(
                    saved.size() == shape
                        && saved.device() == current.device()
                        && saved.f_kind()? == current.f_kind()?,
                    "Qwen3 KV cache does not match input"
                );
            }
            key = Tensor::f_cat(&[&past.key, &key], 1)?;
            value = Tensor::f_cat(&[&past.value, &value], 1)?;
        }
        if let Some(present) = present {
            present.push(LayerKv {
                key: key.shallow_clone(),
                value: value.shallow_clone(),
            });
        }

        let mask = if self.sliding {
            masks.sliding.as_ref()
        } else {
            masks.full.as_ref()
        };
        let mut query = query.f_transpose(1, 2)?;
        let mut key = key.f_transpose(1, 2)?;
        let mut value = value.f_transpose(1, 2)?;
        let groups = self.heads / self.kv_heads;
        let enable_gqa = groups > 1 && mask.is_none() && self.head_dim <= 256;
        let packed_query = groups > 1 && !enable_gqa && seq == 1;
        if packed_query {
            query = query.f_reshape([batch, self.kv_heads, groups, self.head_dim])?;
        } else if groups > 1 && !enable_gqa {
            key = key.f_repeat_interleave_self_int(groups, 1, self.heads)?;
            value = value.f_repeat_interleave_self_int(groups, 1, self.heads)?;
        }
        let out = scaled_dot_product_attention(
            &query,
            &key,
            &value,
            SdpaOptions {
                mask,
                causal: mask.is_none() && seq > 1,
                dropout_p: if train { self.dropout } else { 0.0 },
                scale: Some((self.head_dim as f64).powf(-0.5)),
                enable_gqa,
            },
        )?;
        let out = if packed_query {
            out.f_reshape([batch, self.heads, 1, self.head_dim])?
        } else {
            out
        };
        project(
            &out.f_transpose(1, 2)?
                .f_reshape([batch, seq, self.heads * self.head_dim])?,
            &self.out,
        )
    }
}

#[derive(Debug)]
struct Layer {
    input_layernorm: RmsNorm,
    attention: Attention,
    post_attention_layernorm: RmsNorm,
    gate: nn::Linear,
    up: nn::Linear,
    down: nn::Linear,
}

impl Layer {
    fn new(path: &nn::Path<'_>, cfg: &Qwen3Config, layer: usize) -> Self {
        let dim = cfg.hidden_size;
        let hidden = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let mlp = path / "mlp";
        Self {
            input_layernorm: RmsNorm::new(path / "input_layernorm", dim, eps),
            attention: Attention::new(
                &(path / "self_attn"),
                cfg,
                cfg.layer_type(layer) == AttentionType::SlidingAttention,
            ),
            post_attention_layernorm: RmsNorm::new(path / "post_attention_layernorm", dim, eps),
            gate: linear(&mlp / "gate_proj", dim, hidden, false, cfg),
            up: linear(&mlp / "up_proj", dim, hidden, false, cfg),
            down: linear(&mlp / "down_proj", hidden, dim, false, cfg),
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        rotary: &Rotary,
        masks: &AttentionMasks,
        activation: &str,
        train: bool,
        past: Option<&LayerKv>,
        present: Option<&mut Vec<LayerKv>>,
    ) -> Result<Tensor> {
        let attended = self.attention.forward(
            &self.input_layernorm.forward(x)?,
            rotary,
            masks,
            train,
            past,
            present,
        )?;
        let residual = x.f_add(&attended)?;
        let x = self.post_attention_layernorm.forward(&residual)?;
        let gate = project(&x, &self.gate)?;
        let gate = match activation {
            "gelu" => gate.f_gelu("none")?,
            "gelu_new" => gate.f_gelu("tanh")?,
            "relu" => gate.f_relu()?,
            _ => gate.f_silu()?,
        };
        Ok(residual.f_add(&project(&gate.f_mul(&project(&x, &self.up)?)?, &self.down)?)?)
    }
}

#[derive(Debug)]
pub struct Qwen3Model {
    config: Qwen3Config,
    embed_tokens: nn::Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
}

impl Qwen3Model {
    pub fn new(path: &nn::Path<'_>, config: Qwen3Config) -> Result<Self> {
        config.validate()?;
        let pad = config.pad_token_id.unwrap_or(-1);
        let embed_tokens = nn::embedding(
            path / "embed_tokens",
            config.vocab_size,
            config.hidden_size,
            nn::EmbeddingConfig {
                padding_idx: pad,
                ws_init: nn::Init::Randn {
                    mean: 0.0,
                    stdev: config.initializer_range,
                },
                ..Default::default()
            },
        );
        if pad >= 0 {
            let _guard = no_grad_guard();
            let _ = embed_tokens.ws.f_get(pad)?.f_zero_()?;
        }
        let layers = (0..config.num_hidden_layers)
            .map(|index| Layer::new(&(path / "layers" / index), &config, index))
            .collect();
        let norm = RmsNorm::new(path / "norm", config.hidden_size, config.rms_norm_eps);
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
        })
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let config = Qwen3Config::from_json_file(directory.join("config.json"))?;
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), config)?;
        load_safetensors(directory, &vars, backbone_alias)?;
        Ok((vars, model))
    }

    pub fn forward_t(&self, ids: &Tensor, train: bool) -> Result<Tensor> {
        self.forward_with_options(ids, ModelInputs::default(), train)
    }

    pub fn forward_with_options(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<Tensor> {
        Ok(self.forward_hidden(ids, options, train, None, false)?.0)
    }

    fn forward_hidden(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
        past: Option<&KvCache>,
        cache: bool,
    ) -> Result<(Tensor, KvCache)> {
        let (batch, seq) = ids.size2()?;
        let device = self.embed_tokens.ws.device();
        ensure!(
            batch > 0 && seq > 0 && ids.device() == device && ids.f_kind()? == Kind::Int64,
            "Qwen3 expects nonempty int64 token IDs [batch, sequence] on the model device"
        );
        // Qwen3 text models have no token-type embedding.
        if let Some(types) = options.token_type_ids {
            ensure!(
                types.size() == ids.size() && types.device() == device,
                "token_type_ids must match token shape and device"
            );
        }
        let offset = if let Some(past) = past {
            ensure!(
                past.layers.len() == self.layers.len(),
                "Qwen3 cache layer count mismatch"
            );
            past.sequence_length()?
        } else {
            0
        };
        let total = offset
            .checked_add(seq)
            .ok_or_else(|| anyhow::anyhow!("Qwen3 context length overflow"))?;
        ensure!(
            total <= self.config.max_position_embeddings,
            "input exceeds Qwen3 context capacity"
        );
        let positions = if let Some(positions) = options.position_ids {
            let (rows, len) = positions.size2()?;
            ensure!(
                (rows == 1 || rows == batch)
                    && len == seq
                    && positions.device() == device
                    && positions.f_kind()? == Kind::Int64,
                "Qwen3 position_ids must be int64 [1, seq] or [batch, seq] on the model device"
            );
            positions.shallow_clone()
        } else {
            Tensor::f_arange_start(offset, total, (Kind::Int64, device))?.f_unsqueeze(0)?
        };
        let padding = if let Some(mask) = options.attention_mask {
            ensure!(
                mask.device() == device && mask.size() == [batch, total],
                "Qwen3 attention mask must be [batch, total_sequence] on the model device"
            );
            let visible = mask.f_ne(0)?;
            // All-visible prompts can use the causal flag or mask-free
            // single-token decoding, keeping native GQA kernels available.
            if visible.f_all()?.f_int64_value(&[])? != 0 {
                None
            } else {
                Some(visible.f_reshape([batch, 1, 1, total])?)
            }
        } else {
            None
        };
        let sliding = self.layers.iter().any(|layer| layer.attention.sliding);
        let make_mask = |ones: &Tensor, window: Option<i64>| -> Result<Tensor> {
            let mut mask = ones.f_tril(offset)?;
            if let Some(window) = window {
                mask = mask.f_logical_and(&ones.f_triu(offset - window + 1)?)?;
            }
            if let Some(padding) = &padding {
                mask = mask.f_logical_and(padding)?;
            }
            Ok(mask)
        };
        let needs_full_mask = (offset != 0 && seq > 1) || padding.is_some();
        let (full, sliding) = if needs_full_mask || sliding {
            let ones = Tensor::f_ones([seq, total], (Kind::Bool, device))?;
            let full = needs_full_mask
                .then(|| make_mask(&ones, None))
                .transpose()?;
            let sliding = sliding
                .then(|| make_mask(&ones, self.config.sliding_window))
                .transpose()?;
            (full, sliding)
        } else {
            (None, None)
        };
        let masks = AttentionMasks {
            offset,
            full,
            sliding,
        };
        let mut hidden = Tensor::f_embedding(
            &self.embed_tokens.ws,
            ids,
            self.config.pad_token_id.unwrap_or(-1),
            false,
            false,
        )?;
        let rotary = Rotary::new(&positions, hidden.f_kind()?, &self.config)?;
        let mut layers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(
                &hidden,
                &rotary,
                &masks,
                &self.config.hidden_act,
                train,
                past.map(|past| &past.layers[index]),
                cache.then_some(&mut layers),
            )?;
        }
        Ok((self.norm.forward(&hidden)?, KvCache { layers }))
    }
}

impl BaseModel for Qwen3Model {
    fn forward(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<BaseModelOutput> {
        Ok(BaseModelOutput {
            last_hidden_state: self.forward_with_options(ids, options, train)?,
        })
    }
}

#[derive(Debug)]
pub struct Qwen3ForCausalLm {
    pub model: Qwen3Model,
    lm_head: Option<nn::Linear>,
}

impl Qwen3ForCausalLm {
    pub fn new(path: &nn::Path<'_>, config: Qwen3Config) -> Result<Self> {
        let model = Qwen3Model::new(&(path / "model"), config)?;
        let cfg = model.config();
        let lm_head = (!cfg.tie_word_embeddings).then(|| {
            linear(
                path / "lm_head",
                cfg.hidden_size,
                cfg.vocab_size,
                false,
                cfg,
            )
        });
        Ok(Self { model, lm_head })
    }

    pub fn config(&self) -> &Qwen3Config {
        self.model.config()
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let config = Qwen3Config::from_json_file(directory.join("config.json"))?;
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), config)?;
        load_safetensors(directory, &vars, causal_alias)?;
        Ok((vars, model))
    }

    fn project_logits(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(head) = &self.lm_head {
            project(x, head)
        } else {
            Ok(x.f_linear(&self.model.embed_tokens.ws, None::<&Tensor>)?)
        }
    }

    pub fn forward_t(&self, ids: &Tensor, train: bool) -> Result<Tensor> {
        Ok(self
            .forward_with_options(ids, CausalLmInputs::default(), train)?
            .logits)
    }

    pub fn forward_with_options(
        &self,
        ids: &Tensor,
        options: CausalLmInputs<'_>,
        train: bool,
    ) -> Result<CausalLmOutput> {
        let logits = self.project_logits(&self.model.forward_with_options(
            ids,
            options.into(),
            train,
        )?)?;
        let loss = options
            .labels
            .map(|labels| causal_lm_loss(&logits, labels))
            .transpose()?;
        Ok(CausalLmOutput { logits, loss })
    }

    pub fn forward_cached(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        past: Option<&KvCache>,
    ) -> Result<CachedCausalLmOutput> {
        let _guard = no_grad_guard();
        let (hidden, cache) = self.model.forward_hidden(ids, options, false, past, true)?;
        Ok(CachedCausalLmOutput {
            logits: self.project_logits(&hidden)?,
            cache,
        })
    }
}

impl CausalLanguageModel for Qwen3ForCausalLm {
    fn forward(
        &self,
        ids: &Tensor,
        options: CausalLmInputs<'_>,
        train: bool,
    ) -> Result<CausalLmOutput> {
        self.forward_with_options(ids, options, train)
    }

    fn forward_cached(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        past: Option<&KvCache>,
    ) -> Result<CachedCausalLmOutput> {
        Qwen3ForCausalLm::forward_cached(self, ids, options, past)
    }
}

fn backbone_alias(name: &str) -> Option<String> {
    Some(format!("model.{name}"))
}

fn causal_alias(name: &str) -> Option<String> {
    name.strip_prefix("model.").map(str::to_owned)
}

fn qa_alias(name: &str) -> Option<String> {
    name.strip_prefix("transformer.")
        .map(|name| format!("model.{name}"))
}
