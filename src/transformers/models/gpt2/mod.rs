//! Decoder-only GPT-2 with Hugging Face parameter names and checkpoint layouts.

mod config;
#[cfg(test)]
mod tests;

use std::{collections::HashMap, path::Path};

use crate::torch::kernels::flash_attention::{FlashAttentionOptions, flash_attn};
use anyhow::{Context, Result, ensure};
use tch::{Device, Kind, Reduction, Tensor, nn};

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
    ) -> Result<Tensor> {
        let (batch, seq, dim) = x.size3()?;
        let head_dim = dim / config.n_head;
        let qkv = self.c_attn.forward(&x.apply(&self.ln_1)).split(dim, -1);
        let reshape = |t: &Tensor| t.view([batch, seq, config.n_head, head_dim]);
        let (q, k, v) = (reshape(&qkv[0]), reshape(&qkv[1]), reshape(&qkv[2]));
        let dropout = if train { config.attn_pdrop } else { 0.0 };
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

/// A causal language model with learned absolute positions and a tied output head by default.
#[derive(Debug)]
pub struct Gpt2LmHeadModel {
    config: Gpt2Config,
    wte: nn::Embedding,
    wpe: nn::Embedding,
    h: Vec<Block>,
    ln_f: nn::LayerNorm,
    lm_head: Option<nn::Linear>,
    oxide: bool,
}

/// Optional inputs for the standard token-ID forward path.
#[derive(Debug, Default)]
pub struct Gpt2ForwardOptions<'a> {
    /// [batch, sequence], with nonzero values denoting visible key tokens.
    pub attention_mask: Option<&'a Tensor>,
    /// [1, sequence] or [batch, sequence]. Defaults to positions starting at zero.
    pub position_ids: Option<&'a Tensor>,
    /// [batch, sequence], looked up in the token embedding table.
    pub token_type_ids: Option<&'a Tensor>,
    /// Unshifted [batch, sequence] labels. Use -100 for ignored targets.
    pub labels: Option<&'a Tensor>,
}

#[derive(Debug)]
pub struct Gpt2Output {
    pub logits: Tensor,
    pub loss: Option<Tensor>,
}

impl Gpt2LmHeadModel {
    pub fn new(path: &nn::Path<'_>, config: Gpt2Config) -> Result<Self> {
        config.validate()?;
        let transformer = path / "transformer";
        let weights = nn::Init::Randn {
            mean: 0.0,
            stdev: config.initializer_range,
        };
        let embedding = nn::EmbeddingConfig {
            ws_init: weights,
            ..Default::default()
        };
        let dim = config.n_embd;
        let wte = nn::embedding(&transformer / "wte", config.vocab_size, dim, embedding);
        let wpe = nn::embedding(&transformer / "wpe", config.n_positions, dim, embedding);
        let h = (0..config.n_layer)
            .map(|i| Block::new(&transformer / "h" / i, &config, i))
            .collect();
        let ln_f = nn::layer_norm(
            &transformer / "ln_f",
            vec![dim],
            nn::LayerNormConfig {
                eps: config.layer_norm_epsilon,
                ..Default::default()
            },
        );
        let lm_head = (!config.tie_word_embeddings).then(|| {
            nn::linear(
                path / "lm_head",
                dim,
                config.vocab_size,
                nn::LinearConfig {
                    ws_init: weights,
                    bias: false,
                    ..Default::default()
                },
            )
        });
        Ok(Self {
            config,
            wte,
            wpe,
            h,
            ln_f,
            lm_head,
            oxide: false,
        })
    }

    pub fn config(&self) -> &Gpt2Config {
        &self.config
    }

    /// Use CUDA Oxide for supported low-precision causal attention calls.
    pub fn with_flash_attention(mut self) -> Self {
        self.oxide = true;
        self
    }

    /// Load a local Hugging Face GPT-2 snapshot with config.json and model.safetensors.
    ///
    /// Accepts full causal-LM checkpoints and the original unprefixed GPT-2
    /// checkpoint. Keep the returned VarStore to save, move or train the model.
    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let config = Gpt2Config::from_json_file(directory.join("config.json"))?;
        let path = directory.join("model.safetensors");
        let source: HashMap<_, _> = Tensor::read_safetensors(&path)
            .with_context(|| format!("loading GPT-2 weights from {}", path.display()))?
            .into_iter()
            .collect();
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), config)?;
        tch::no_grad(|| -> Result<()> {
            for (name, mut target) in vars.variables() {
                let value = source
                    .get(&name)
                    .or_else(|| {
                        name.strip_prefix("transformer.")
                            .and_then(|key| source.get(key))
                    })
                    .with_context(|| {
                        format!("missing GPT-2 weight {name} in {}", path.display())
                    })?;
                ensure!(
                    value.size() == target.size(),
                    "{name}: checkpoint shape {:?}, model shape {:?}",
                    value.size(),
                    target.size()
                );
                ensure!(
                    matches!(
                        value.kind(),
                        Kind::Float | Kind::Half | Kind::BFloat16 | Kind::Double
                    ),
                    "{name}: expected a floating-point checkpoint weight"
                );
                target
                    .f_copy_(value)
                    .with_context(|| format!("copying GPT-2 weight {name}"))?;
            }
            Ok(())
        })?;
        Ok((vars, model))
    }

    /// Compute logits with shape [batch, sequence, vocab_size].
    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        Ok(self
            .forward_with_options(input_ids, Gpt2ForwardOptions::default(), train)?
            .logits)
    }

    /// Compute logits and optional shifted-label cross-entropy.
    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: Gpt2ForwardOptions<'_>,
        train: bool,
    ) -> Result<Gpt2Output> {
        let (batch, seq) = input_ids.size2()?;
        let device = self.wte.ws.device();
        ensure!(
            batch > 0 && seq > 0 && seq <= self.config.n_positions,
            "input must fit GPT-2 context"
        );
        ensure!(
            input_ids.device() == device && input_ids.kind() == Kind::Int64,
            "input_ids must be int64 on the model device"
        );
        for (name, tensor) in [
            ("attention_mask", options.attention_mask),
            ("token_type_ids", options.token_type_ids),
            ("labels", options.labels),
        ] {
            if let Some(tensor) = tensor {
                ensure!(
                    tensor.size() == [batch, seq] && tensor.device() == device,
                    "{name} must have shape [{batch}, {seq}] on the model device"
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
            Tensor::arange(seq, (Kind::Int64, device)).unsqueeze(0)
        };
        let embed = |table: &nn::Embedding, indices: &Tensor| {
            Tensor::f_embedding(&table.ws, indices, -1, false, false)
        };
        let mut x = embed(&self.wte, input_ids)? + embed(&self.wpe, &positions)?;
        if let Some(types) = options.token_type_ids {
            x = x + embed(&self.wte, types)?;
        }
        x = x.dropout(self.config.embd_pdrop, train);
        let mask = options.attention_mask.map(|mask| {
            let causal = Tensor::ones([seq, seq], (Kind::Bool, device)).tril(0);
            causal.logical_and(&mask.ne(0).view([batch, 1, 1, seq]))
        });
        for layer in &self.h {
            x = layer.forward(&x, mask.as_ref(), &self.config, train, self.oxide)?;
        }
        let x = x.apply(&self.ln_f);
        let logits = match &self.lm_head {
            Some(head) => x.apply(head),
            None => x.linear(&self.wte.ws, None::<&Tensor>),
        };
        let loss = options
            .labels
            .map(|labels| -> Result<Tensor> {
                // The final logit has no next token within this input.
                let shifted = logits
                    .narrow(1, 0, seq - 1)
                    .reshape([-1, self.config.vocab_size]);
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
}
