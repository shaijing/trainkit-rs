//! Decoder-only GPT-2 with Hugging Face parameter names and checkpoint layouts.

mod config;
mod registration;
pub use registration::REGISTRATION;
#[cfg(test)]
mod tests;
pub mod tokenization_gpt2;

use std::path::Path;

use crate::torch::kernels::flash_attention::{FlashAttentionOptions, flash_attn};
use anyhow::{Result, ensure};
use tch::{Device, Kind, Reduction, Tensor, nn, no_grad_guard};

use crate::transformers::generation::{CachedCausalLmOutput, KvCache, LayerKv};

use super::auto::{
    BaseModel, BaseModelOutput, CausalLanguageModel, ModelInputs, checkpoint::load_safetensors,
};

pub use super::auto::{CausalLmInputs as Gpt2ForwardOptions, CausalLmOutput as Gpt2Output};
pub use config::Gpt2Config;

#[derive(Debug)]
struct Conv1d {
    weight: Tensor,
    bias: Tensor,
}

impl Conv1d {
    fn new(path: nn::Path<'_>, input: i64, output: i64, stdev: f64) -> Self {
        // GPT-2 Conv1D stores [input, output], matching the checkpoint.
        let weight = path.var(
            "weight",
            &[input, output],
            nn::Init::Randn { mean: 0.0, stdev },
        );
        let bias = path.zeros("bias", &[output]);
        Self { weight, bias }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        x.linear(&self.weight.transpose(0, 1), Some(&self.bias))
    }
}

#[derive(Debug)]
struct Block {
    ln_1: nn::LayerNorm,
    c_attn: Conv1d,
    attn_proj: Conv1d,
    ln_2: nn::LayerNorm,
    c_fc: Conv1d,
    mlp_proj: Conv1d,
    scale: f64,
}

impl Block {
    fn new(path: nn::Path<'_>, config: &Gpt2Config, layer: usize) -> Self {
        let dim = config.n_embd;
        let inner = config.n_inner.unwrap_or(4 * dim);
        let normal = config.initializer_range;
        let residual = normal / (2.0 * config.n_layer as f64).sqrt();
        let norm = nn::LayerNormConfig {
            eps: config.layer_norm_epsilon,
            ..Default::default()
        };
        let mut scale = 1.0;
        if config.scale_attn_weights {
            scale /= ((dim / config.n_head) as f64).sqrt();
        }
        if config.scale_attn_by_inverse_layer_idx {
            scale /= (layer + 1) as f64;
        }
        let attn = &path / "attn";
        let mlp = &path / "mlp";
        Self {
            ln_1: nn::layer_norm(&path / "ln_1", vec![dim], norm),
            c_attn: Conv1d::new(&attn / "c_attn", dim, 3 * dim, normal),
            attn_proj: Conv1d::new(&attn / "c_proj", dim, dim, residual),
            ln_2: nn::layer_norm(&path / "ln_2", vec![dim], norm),
            c_fc: Conv1d::new(&mlp / "c_fc", dim, inner, normal),
            mlp_proj: Conv1d::new(&mlp / "c_proj", inner, dim, residual),
            scale,
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        config: &Gpt2Config,
        train: bool,
        oxide: bool,
        past: Option<&LayerKv>,
        present: Option<&mut Vec<LayerKv>>,
    ) -> Result<Tensor> {
        let (batch, seq, dim) = x.size3()?;
        let head_dim = dim / config.n_head;
        let qkv = self.c_attn.forward(&x.apply(&self.ln_1)).split(dim, -1);
        let reshape = |t: &Tensor| t.view([batch, seq, config.n_head, head_dim]);
        let (q, mut k, mut v) = (reshape(&qkv[0]), reshape(&qkv[1]), reshape(&qkv[2]));
        let dropout = if train { config.attn_pdrop } else { 0.0 };
        if let Some(past) = past {
            let expected = [batch, config.n_head, head_dim];
            for tensor in [&past.key, &past.value] {
                let (b, _, h, d) = tensor.size4()?;
                ensure!(
                    [b, h, d] == expected
                        && tensor.device() == q.device()
                        && tensor.f_kind()? == q.f_kind()?,
                    "KV cache shape, device or dtype does not match GPT-2"
                );
            }
            ensure!(
                past.key.size() == past.value.size(),
                "GPT-2 cache key and value shapes differ"
            );
            k = Tensor::f_cat(&[&past.key, &k], 1)?;
            v = Tensor::f_cat(&[&past.value, &v], 1)?;
        }
        if let Some(present) = present {
            present.push(LayerKv {
                key: k.shallow_clone(),
                value: v.shallow_clone(),
            });
        }
        let attention = if oxide
            && mask.is_none()
            && dropout == 0.0
            && !config.reorder_and_upcast_attn
            && q.device().is_cuda()
            && matches!(q.kind(), Kind::Half | Kind::BFloat16)
            && (8..=256).contains(&head_dim)
            && head_dim % 8 == 0
        {
            let options = FlashAttentionOptions {
                causal: true,
                scale: Some(self.scale as f32),
                ..Default::default()
            };
            flash_attn(&q, &k, &v, options, Default::default())?.0
        } else {
            let prepare = |t: Tensor| {
                let t = t.transpose(1, 2);
                if config.reorder_and_upcast_attn && matches!(t.kind(), Kind::Half | Kind::BFloat16)
                {
                    t.to_kind(Kind::Float)
                } else {
                    t
                }
            };
            let kind = v.kind();
            Tensor::f_scaled_dot_product_attention(
                &prepare(q),
                &prepare(k),
                &prepare(v),
                mask,
                dropout,
                mask.is_none(),
                Some(self.scale),
                false,
            )?
            .to_kind(kind)
            .transpose(1, 2)
        };
        let x = x + self
            .attn_proj
            .forward(&attention.reshape([batch, seq, dim]))
            .dropout(config.resid_pdrop, train);
        let intermediate = self.c_fc.forward(&x.apply(&self.ln_2));
        let intermediate = match config.activation_function.as_str() {
            "gelu" => intermediate.gelu("none"),
            "relu" => intermediate.relu(),
            "silu" => intermediate.silu(),
            _ => intermediate.gelu("tanh"),
        };
        Ok(x + self
            .mlp_proj
            .forward(&intermediate)
            .dropout(config.resid_pdrop, train))
    }
}

/// GPT-2 backbone with learned absolute positions.
#[derive(Debug)]
pub struct Gpt2Model {
    config: Gpt2Config,
    wte: nn::Embedding,
    wpe: nn::Embedding,
    h: Vec<Block>,
    ln_f: nn::LayerNorm,
    oxide: bool,
}

impl Gpt2Model {
    pub fn new(path: &nn::Path<'_>, config: Gpt2Config) -> Result<Self> {
        config.validate()?;
        let embedding = nn::EmbeddingConfig {
            ws_init: nn::Init::Randn {
                mean: 0.0,
                stdev: config.initializer_range,
            },
            ..Default::default()
        };
        let dim = config.n_embd;
        let wte = nn::embedding(path / "wte", config.vocab_size, dim, embedding);
        let wpe = nn::embedding(path / "wpe", config.n_positions, dim, embedding);
        let h = (0..config.n_layer)
            .map(|i| Block::new(path / "h" / i, &config, i))
            .collect();
        let ln_f = nn::layer_norm(
            path / "ln_f",
            vec![dim],
            nn::LayerNormConfig {
                eps: config.layer_norm_epsilon,
                ..Default::default()
            },
        );
        Ok(Self {
            config,
            wte,
            wpe,
            h,
            ln_f,
            oxide: false,
        })
    }

    pub fn config(&self) -> &Gpt2Config {
        &self.config
    }

    /// Returns the final hidden state with shape [batch, sequence, hidden_size].
    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        self.forward_hidden(input_ids, ModelInputs::default(), train)
    }

    pub fn forward_hidden(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<Tensor> {
        Ok(self
            .forward_hidden_impl(input_ids, options, train, None, false)?
            .0)
    }

    fn forward_hidden_impl(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
        past: Option<&KvCache>,
        cache_output: bool,
    ) -> Result<(Tensor, KvCache)> {
        let (batch, seq) = input_ids.size2()?;
        let offset = if let Some(past) = past {
            ensure!(
                past.layers.len() == self.h.len(),
                "GPT-2 KV cache layer count mismatch"
            );
            let length = past.sequence_length()?;
            for layer in &past.layers {
                ensure!(
                    layer.key.size4()?.1 == length && layer.value.size4()?.1 == length,
                    "GPT-2 KV cache layers must have the same sequence length"
                );
            }
            length
        } else {
            0
        };
        let total = offset
            .checked_add(seq)
            .ok_or_else(|| anyhow::anyhow!("GPT-2 context length overflow"))?;
        let device = self.wte.ws.device();
        ensure!(
            batch > 0 && seq > 0 && total <= self.config.n_positions,
            "input must fit GPT-2 context"
        );
        ensure!(
            input_ids.device() == device && input_ids.kind() == Kind::Int64,
            "input_ids must be int64 on the model device"
        );
        for (name, tensor) in [
            ("attention_mask", options.attention_mask),
            ("token_type_ids", options.token_type_ids),
        ] {
            if let Some(tensor) = tensor {
                let width = if name == "attention_mask" { total } else { seq };
                ensure!(
                    tensor.size() == [batch, width] && tensor.device() == device,
                    "{name} must have shape [{batch}, {width}] on the model device"
                );
                ensure!(
                    name == "attention_mask" || tensor.kind() == Kind::Int64,
                    "{name} must be int64"
                );
            }
        }
        let positions = if let Some(positions) = options.position_ids {
            let (rows, length) = positions.size2()?;
            ensure!(
                (rows == 1 || rows == batch)
                    && length == seq
                    && positions.device() == device
                    && positions.kind() == Kind::Int64,
                "position_ids must be int64 [1, {seq}] or [{batch}, {seq}] on the model device"
            );
            positions.shallow_clone()
        } else {
            Tensor::f_arange_start(offset, total, (Kind::Int64, device))?.f_unsqueeze(0)?
        };
        let embed = |table: &nn::Embedding, indices: &Tensor| {
            Tensor::f_embedding(&table.ws, indices, -1, false, false)
        };
        let mut x = embed(&self.wte, input_ids)? + embed(&self.wpe, &positions)?;
        if let Some(types) = options.token_type_ids {
            x = x + embed(&self.wte, types)?;
        }
        x = x.dropout(self.config.embd_pdrop, train);
        let mask = if options.attention_mask.is_some() || offset > 0 {
            let causal = Tensor::f_ones([seq, total], (Kind::Bool, device))?.f_tril(offset)?;
            Some(match options.attention_mask {
                Some(mask) => {
                    causal.f_logical_and(&mask.f_ne(0)?.f_reshape([batch, 1, 1, total])?)?
                }
                None => causal,
            })
        } else {
            None
        };
        let mut present = Vec::new();
        for (index, layer) in self.h.iter().enumerate() {
            x = layer.forward(
                &x,
                mask.as_ref(),
                &self.config,
                train,
                self.oxide,
                past.map(|cache| &cache.layers[index]),
                cache_output.then_some(&mut present),
            )?;
        }
        Ok((x.apply(&self.ln_f), KvCache { layers: present }))
    }
}

impl BaseModel for Gpt2Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<BaseModelOutput> {
        Ok(BaseModelOutput {
            last_hidden_state: self.forward_hidden(input_ids, options, train)?,
        })
    }
}

fn backbone_checkpoint_alias(name: &str) -> Option<String> {
    Some(format!("transformer.{name}"))
}

fn lm_checkpoint_alias(name: &str) -> Option<String> {
    name.strip_prefix("transformer.").map(str::to_owned)
}

/// GPT-2 causal language model with a tied output head by default.
#[derive(Debug)]
pub struct Gpt2LmHeadModel {
    transformer: Gpt2Model,
    lm_head: Option<nn::Linear>,
}

impl Gpt2LmHeadModel {
    pub fn new(path: &nn::Path<'_>, config: Gpt2Config) -> Result<Self> {
        let transformer = Gpt2Model::new(&(path / "transformer"), config)?;
        let config = transformer.config();
        let lm_head = (!config.tie_word_embeddings).then(|| {
            nn::linear(
                path / "lm_head",
                config.n_embd,
                config.vocab_size,
                nn::LinearConfig {
                    ws_init: nn::Init::Randn {
                        mean: 0.0,
                        stdev: config.initializer_range,
                    },
                    bias: false,
                    ..Default::default()
                },
            )
        });
        Ok(Self {
            transformer,
            lm_head,
        })
    }

    pub fn config(&self) -> &Gpt2Config {
        self.transformer.config()
    }

    /// Use CUDA Oxide for supported low-precision causal attention calls.
    pub fn with_flash_attention(mut self) -> Self {
        self.transformer.oxide = true;
        self
    }

    /// Loads a local Hugging Face snapshot with single-file or sharded SafeTensors.
    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let config = Gpt2Config::from_json_file(directory.join("config.json"))?;
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), config)?;
        load_safetensors(directory, &vars, lm_checkpoint_alias)?;
        Ok((vars, model))
    }

    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        Ok(self
            .forward_with_options(input_ids, Gpt2ForwardOptions::default(), train)?
            .logits)
    }

    /// Computes logits and optional shifted-label cross-entropy.
    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: Gpt2ForwardOptions<'_>,
        train: bool,
    ) -> Result<Gpt2Output> {
        let seq = input_ids.size2()?.1;
        if let Some(labels) = options.labels {
            ensure!(
                labels.size() == input_ids.size()
                    && labels.device() == self.transformer.wte.ws.device(),
                "labels must match the input shape and model device"
            );
            ensure!(labels.kind() == Kind::Int64, "labels must be int64");
        }
        let x = self
            .transformer
            .forward_hidden(input_ids, options.into(), train)?;
        let logits = self.project_logits(&x)?;
        let loss = options
            .labels
            .map(|labels| -> Result<Tensor> {
                // The final logit has no next token within this input.
                let shifted = logits
                    .narrow(1, 0, seq - 1)
                    .reshape([-1, self.config().vocab_size]);
                let labels = labels.narrow(1, 1, seq - 1).reshape([-1]);
                let sum = shifted.to_kind(Kind::Float).f_cross_entropy_loss(
                    &labels,
                    None::<&Tensor>,
                    Reduction::Sum,
                    -100,
                    0.0,
                )?;
                Ok(sum / labels.ne(-100).sum(Kind::Float).clamp_min(1.0))
            })
            .transpose()?;
        Ok(Gpt2Output { logits, loss })
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        Ok(match &self.lm_head {
            Some(head) => hidden.f_linear(&head.ws, head.bs.as_ref())?,
            None => hidden.f_linear(&self.transformer.wte.ws, None::<&Tensor>)?,
        })
    }

    pub fn forward_cached(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        past: Option<&KvCache>,
    ) -> Result<CachedCausalLmOutput> {
        let _guard = no_grad_guard();
        let (hidden, cache) = self
            .transformer
            .forward_hidden_impl(input_ids, options, false, past, true)?;
        Ok(CachedCausalLmOutput {
            logits: self.project_logits(&hidden)?,
            cache,
        })
    }
}

impl CausalLanguageModel for Gpt2LmHeadModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: Gpt2ForwardOptions<'_>,
        train: bool,
    ) -> Result<Gpt2Output> {
        self.forward_with_options(input_ids, options, train)
    }

    fn forward_cached(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        past: Option<&KvCache>,
    ) -> Result<CachedCausalLmOutput> {
        Gpt2LmHeadModel::forward_cached(self, input_ids, options, past)
    }
}
