//! GPT-Neo decoder with global and sliding-window attention.

mod config;
mod heads;
mod registration;
#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor, nn, no_grad_guard};

use crate::transformers::{
    generation::{CachedCausalLmOutput, KvCache, LayerKv},
    loss::causal_lm_loss,
    models::auto::{
        BaseModel, BaseModelOutput, CausalLanguageModel, CausalLmInputs, CausalLmOutput,
        ModelConfig, ModelInputs, checkpoint::load_safetensors,
    },
};

pub use config::{AttentionType, EosTokenIds, GptNeoConfig, GptNeoProblemType};
pub use heads::{
    GptNeoForQuestionAnswering, GptNeoForSequenceClassification, GptNeoForTokenClassification,
};
pub use registration::REGISTRATION;

fn normal(cfg: &GptNeoConfig) -> nn::Init {
    nn::Init::Randn {
        mean: 0.0,
        stdev: cfg.initializer_range,
    }
}

fn linear(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    bias: bool,
    cfg: &GptNeoConfig,
) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: normal(cfg),
            bs_init: Some(nn::Init::Const(0.0)),
            bias,
        },
    )
}

fn norm(path: nn::Path<'_>, cfg: &GptNeoConfig) -> nn::LayerNorm {
    nn::layer_norm(
        path,
        vec![cfg.hidden_size],
        nn::LayerNormConfig {
            eps: cfg.layer_norm_epsilon,
            ..Default::default()
        },
    )
}

fn project(input: &Tensor, layer: &nn::Linear) -> Result<Tensor> {
    Ok(input.f_linear(&layer.ws, layer.bs.as_ref())?)
}

#[derive(Debug)]
struct Block {
    ln_1: nn::LayerNorm,
    q: nn::Linear,
    k: nn::Linear,
    v: nn::Linear,
    out: nn::Linear,
    ln_2: nn::LayerNorm,
    fc: nn::Linear,
    proj: nn::Linear,
    attention: AttentionType,
}

impl Block {
    fn new(path: &nn::Path<'_>, cfg: &GptNeoConfig, attention: AttentionType) -> Self {
        let dim = cfg.hidden_size;
        let inner = cfg.intermediate_size.unwrap_or(dim * 4);
        let attn = path / "attn" / "attention";
        let mlp = path / "mlp";
        let k = linear(&attn / "k_proj", dim, dim, false, cfg);
        let v = linear(&attn / "v_proj", dim, dim, false, cfg);
        let q = linear(&attn / "q_proj", dim, dim, false, cfg);
        Self {
            ln_1: norm(path / "ln_1", cfg),
            q,
            k,
            v,
            out: linear(&attn / "out_proj", dim, dim, true, cfg),
            ln_2: norm(path / "ln_2", cfg),
            fc: linear(&mlp / "c_fc", dim, inner, true, cfg),
            proj: linear(&mlp / "c_proj", inner, dim, true, cfg),
            attention,
        }
    }

    fn forward(
        &self,
        input: &Tensor,
        masks: &AttentionMasks,
        cfg: &GptNeoConfig,
        train: bool,
        past: Option<&LayerKv>,
        present: Option<&mut Vec<LayerKv>>,
    ) -> Result<Tensor> {
        let (batch, seq, dim) = input.size3()?;
        let head_dim = dim / cfg.num_heads;
        let normalized = input.apply(&self.ln_1);
        let split = |linear| -> Result<Tensor> {
            Ok(project(&normalized, linear)?.f_reshape([batch, seq, cfg.num_heads, head_dim])?)
        };
        let q = split(&self.q)?;
        let mut key = split(&self.k)?;
        let mut value = split(&self.v)?;
        if let Some(past) = past {
            let shape = [batch, masks.offset, cfg.num_heads, head_dim];
            for (cached, projected) in [(&past.key, &key), (&past.value, &value)] {
                ensure!(
                    cached.size() == shape
                        && cached.device() == projected.device()
                        && cached.f_kind()? == projected.f_kind()?,
                    "GPT-Neo KV cache does not match input"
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

        // GPT-Neo's eager attention uses unscaled FP32 query–key scores.
        let q = q.f_transpose(1, 2)?.f_to_kind(Kind::Float)?;
        let k = key.f_permute([0, 2, 3, 1])?.f_to_kind(Kind::Float)?;
        let v = value.f_transpose(1, 2)?;
        let causal = match self.attention {
            AttentionType::Global => &masks.global,
            AttentionType::Local => &masks.local,
        };
        let mut scores = q.f_matmul(&k)?.f_masked_fill(causal, f64::from(f32::MIN))?;
        if let Some(padding) = &masks.padding {
            scores = scores.f_add(padding)?;
        }
        let attention = scores
            .f_softmax(-1, None)?
            .f_to_kind(v.f_kind()?)?
            .f_dropout(cfg.attention_dropout, train)?
            .f_matmul(&v)?
            .f_transpose(1, 2)?
            .f_reshape([batch, seq, dim])?;
        let hidden =
            input.f_add(&project(&attention, &self.out)?.f_dropout(cfg.resid_dropout, train)?)?;
        let ff = project(&hidden.apply(&self.ln_2), &self.fc)?;
        let ff = match cfg.activation_function.as_str() {
            "relu" => ff.f_relu()?,
            "silu" => ff.f_silu()?,
            "gelu" => ff.f_gelu("none")?,
            _ => ff.f_gelu("tanh")?,
        };
        Ok(hidden.f_add(&project(&ff, &self.proj)?.f_dropout(cfg.resid_dropout, train)?)?)
    }
}

struct AttentionMasks {
    offset: i64,
    /// True means blocked.
    global: Tensor,
    local: Tensor,
    padding: Option<Tensor>,
}

#[derive(Debug)]
pub struct GptNeoModel {
    config: GptNeoConfig,
    wte: nn::Embedding,
    wpe: nn::Embedding,
    blocks: Vec<Block>,
    ln_f: nn::LayerNorm,
}

impl GptNeoModel {
    pub fn new(path: &nn::Path<'_>, config: GptNeoConfig) -> Result<Self> {
        config.validate()?;
        let dim = config.hidden_size;
        let embedding = nn::EmbeddingConfig {
            ws_init: normal(&config),
            ..Default::default()
        };
        let wte = nn::embedding(path / "wte", config.vocab_size, dim, embedding);
        let wpe = nn::embedding(path / "wpe", config.max_position_embeddings, dim, embedding);
        let blocks = config
            .attention_layers()?
            .into_iter()
            .enumerate()
            .map(|(i, attention)| Block::new(&(path / "h" / i), &config, attention))
            .collect();
        let ln_f = norm(path / "ln_f", &config);
        Ok(Self {
            config,
            wte,
            wpe,
            blocks,
            ln_f,
        })
    }

    pub fn config(&self) -> &GptNeoConfig {
        &self.config
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let cfg = GptNeoConfig::from_json_file(directory.join("config.json"))?;
        let variables = nn::VarStore::new(device);
        let model = Self::new(&variables.root(), cfg)?;
        load_safetensors(directory, &variables, backbone_alias)?;
        Ok((variables, model))
    }

    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        self.forward_with_options(input_ids, ModelInputs::default(), train)
    }

    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<Tensor> {
        Ok(self
            .forward_hidden(input_ids, options, train, None, false)?
            .0)
    }

    fn forward_hidden(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
        past: Option<&KvCache>,
        use_cache: bool,
    ) -> Result<(Tensor, KvCache)> {
        let (batch, seq) = ids.size2()?;
        let device = self.wte.ws.device();
        ensure!(
            ids.device() == device && ids.f_kind()? == Kind::Int64 && batch > 0 && seq > 0,
            "GPT-Neo input_ids must be a nonempty int64 [batch, sequence] tensor on the model device"
        );
        let offset = if let Some(past) = past {
            ensure!(
                past.layers.len() == self.blocks.len(),
                "GPT-Neo KV cache layer count mismatch"
            );
            past.sequence_length()?
        } else {
            0
        };
        let total = offset
            .checked_add(seq)
            .ok_or_else(|| anyhow::anyhow!("GPT-Neo context length overflow"))?;
        ensure!(
            total <= self.config.max_position_embeddings,
            "input exceeds GPT-Neo context"
        );
        let axis = |ids: &Tensor, name: &str| -> Result<()> {
            let (rows, columns) = ids.size2()?;
            ensure!(
                ids.device() == device
                    && ids.f_kind()? == Kind::Int64
                    && (rows == 1 || rows == batch)
                    && columns == seq,
                "{name} must be int64 [1, {seq}] or [{batch}, {seq}] on the model device"
            );
            Ok(())
        };
        let positions = match options.position_ids {
            Some(ids) => {
                axis(ids, "position_ids")?;
                ids.shallow_clone()
            }
            None => Tensor::f_arange_start(offset, total, (Kind::Int64, device))?.f_unsqueeze(0)?,
        };
        let embed = |table: &nn::Embedding, ids: &Tensor| {
            Tensor::f_embedding(&table.ws, ids, -1, false, false)
        };
        let mut hidden = embed(&self.wte, ids)?.f_add(&embed(&self.wpe, &positions)?)?;
        if let Some(types) = options.token_type_ids {
            axis(types, "token_type_ids")?;
            hidden = hidden.f_add(&embed(&self.wte, types)?)?;
        }
        hidden = hidden.f_dropout(self.config.embed_dropout, train)?;

        let ones = Tensor::f_ones([seq, total], (Kind::Bool, device))?;
        let global = ones.f_triu(offset + 1)?;
        let local = if self
            .blocks
            .iter()
            .any(|block| block.attention == AttentionType::Local)
        {
            global.f_logical_or(&ones.f_tril(offset - self.config.window_size)?)?
        } else {
            global.shallow_clone()
        };
        let padding = options
            .attention_mask
            .map(|mask| -> Result<_> {
                ensure!(
                    mask.device() == device && mask.size() == [batch, total],
                    "attention_mask must be [batch, total_sequence] on the model device"
                );
                let min = match hidden.f_kind()? {
                    Kind::Half => -65_504.0,
                    Kind::BFloat16 => -3.3895313892515355e38,
                    Kind::Double => f64::MIN,
                    _ => f64::from(f32::MIN),
                };
                let kind = if hidden.f_kind()? == Kind::Double {
                    Kind::Double
                } else {
                    Kind::Float
                };
                let masked = mask.f_eq(0)?.f_reshape([batch, 1, 1, total])?;
                let mask = global.f_logical_or(&masked)?;
                Ok(Tensor::f_zeros([batch, 1, seq, total], (kind, device))?
                    .f_masked_fill(&mask, min)?)
            })
            .transpose()?;
        let masks = AttentionMasks {
            offset,
            global,
            local,
            padding,
        };
        let mut layers = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            hidden = block.forward(
                &hidden,
                &masks,
                &self.config,
                train,
                past.map(|past| &past.layers[i]),
                use_cache.then_some(&mut layers),
            )?;
        }
        Ok((hidden.apply(&self.ln_f), KvCache { layers }))
    }
}

impl BaseModel for GptNeoModel {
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
pub struct GptNeoForCausalLm {
    pub transformer: GptNeoModel,
    lm_head: Option<nn::Linear>,
}

impl GptNeoForCausalLm {
    pub fn new(path: &nn::Path<'_>, cfg: GptNeoConfig) -> Result<Self> {
        let transformer = GptNeoModel::new(&(path / "transformer"), cfg)?;
        let cfg = transformer.config();
        let lm_head = (!cfg.tie_word_embeddings).then(|| {
            linear(
                path / "lm_head",
                cfg.hidden_size,
                cfg.vocab_size,
                false,
                cfg,
            )
        });
        Ok(Self {
            transformer,
            lm_head,
        })
    }

    pub fn config(&self) -> &GptNeoConfig {
        self.transformer.config()
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let cfg = GptNeoConfig::from_json_file(directory.join("config.json"))?;
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), cfg)?;
        load_safetensors(directory, &vars, causal_alias)?;
        Ok((vars, model))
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
        let hidden = self
            .transformer
            .forward_with_options(ids, options.into(), train)?;
        let logits = self.project_logits(&hidden)?;
        let loss = options
            .labels
            .map(|labels| causal_lm_loss(&logits, labels))
            .transpose()?;
        Ok(CausalLmOutput { logits, loss })
    }

    fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        if let Some(head) = &self.lm_head {
            project(hidden, head)
        } else {
            Ok(hidden.f_linear(&self.transformer.wte.ws, None::<&Tensor>)?)
        }
    }

    pub fn forward_cached(
        &self,
        ids: &Tensor,
        options: ModelInputs<'_>,
        past: Option<&KvCache>,
    ) -> Result<CachedCausalLmOutput> {
        let _guard = no_grad_guard();
        let (hidden, cache) = self
            .transformer
            .forward_hidden(ids, options, false, past, true)?;
        Ok(CachedCausalLmOutput {
            logits: self.project_logits(&hidden)?,
            cache,
        })
    }
}

impl CausalLanguageModel for GptNeoForCausalLm {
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
        GptNeoForCausalLm::forward_cached(self, ids, options, past)
    }
}

fn backbone_alias(name: &str) -> Option<String> {
    Some(format!("transformer.{name}"))
}

fn causal_alias(name: &str) -> Option<String> {
    name.strip_prefix("transformer.").map(str::to_owned)
}
