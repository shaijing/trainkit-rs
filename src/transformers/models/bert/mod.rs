//! BERT encoder and pooler with Hugging Face parameter names.

mod config;
mod heads;
#[cfg(test)]
mod tests;
pub mod tokenization_bert;

use std::path::Path;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor, nn, no_grad_guard};

use super::auto::{
    BaseModel, BaseModelOutput, ModelConfig, ModelInputs, checkpoint::load_safetensors,
};
use crate::torch::nn::{
    Dropout, Gelu, Relu, Silu, Tanh,
    attention::{SdpaOptions, scaled_dot_product_attention},
};

pub use super::auto::ModelInputs as BertForwardOptions;
pub use config::{BertConfig, BertProblemType};
pub use heads::{
    BertForMaskedLm, BertForQuestionAnswering, BertForSequenceClassification,
    BertForTokenClassification,
};
pub(super) use heads::{masked_lm_checkpoint_alias, sequence_classifier_checkpoint_alias};

fn normal(config: &BertConfig) -> nn::Init {
    nn::Init::Randn {
        mean: 0.0,
        stdev: config.initializer_range,
    }
}

fn linear(path: nn::Path<'_>, input: i64, output: i64, config: &BertConfig) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: normal(config),
            bs_init: Some(nn::Init::Const(0.0)),
            bias: true,
        },
    )
}

fn activate(input: &Tensor, config: &BertConfig) -> Tensor {
    match config.hidden_act.as_str() {
        "relu" => input.apply(&Relu),
        "silu" => input.apply(&Silu),
        act => input.apply(&Gelu {
            approximate: act != "gelu",
        }),
    }
}

fn layer_norm(path: nn::Path<'_>, config: &BertConfig) -> nn::LayerNorm {
    nn::layer_norm(
        path,
        vec![config.hidden_size],
        nn::LayerNormConfig {
            eps: config.layer_norm_eps,
            ..Default::default()
        },
    )
}

#[derive(Debug)]
struct Embeddings {
    word: nn::Embedding,
    position: nn::Embedding,
    token_type: nn::Embedding,
    norm: nn::LayerNorm,
    dropout: Dropout,
    pad_id: i64,
}

impl Embeddings {
    fn new(path: &nn::Path<'_>, config: &BertConfig) -> Result<Self> {
        let pad_id = config.pad_token_id.unwrap_or(-1);
        let embedding = nn::EmbeddingConfig {
            ws_init: normal(config),
            ..Default::default()
        };
        let word = nn::embedding(
            path / "word_embeddings",
            config.vocab_size,
            config.hidden_size,
            nn::EmbeddingConfig {
                padding_idx: pad_id,
                ..embedding
            },
        );
        if pad_id >= 0 {
            let _guard = no_grad_guard();
            let _ = word.ws.f_get(pad_id)?.f_zero_()?;
        }
        Ok(Self {
            word,
            position: nn::embedding(
                path / "position_embeddings",
                config.max_position_embeddings,
                config.hidden_size,
                embedding,
            ),
            token_type: nn::embedding(
                path / "token_type_embeddings",
                config.type_vocab_size,
                config.hidden_size,
                embedding,
            ),
            norm: layer_norm(path / "LayerNorm", config),
            dropout: Dropout {
                p: config.hidden_dropout_prob,
            },
            pad_id,
        })
    }

    fn forward(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        types: &Tensor,
        train: bool,
    ) -> Result<Tensor> {
        let word = Tensor::f_embedding(&self.word.ws, ids, self.pad_id, false, false)?;
        let token_type = Tensor::f_embedding(&self.token_type.ws, types, -1, false, false)?;
        let position = Tensor::f_embedding(&self.position.ws, positions, -1, false, false)?;
        Ok(word
            .f_add(&token_type)?
            .f_add(&position)?
            .apply(&self.norm)
            .apply_t(&self.dropout, train))
    }
}

#[derive(Debug)]
struct ResidualOutput {
    dense: nn::Linear,
    norm: nn::LayerNorm,
    dropout: Dropout,
}

impl ResidualOutput {
    fn new(path: &nn::Path<'_>, input: i64, config: &BertConfig) -> Self {
        Self {
            dense: linear(path / "dense", input, config.hidden_size, config),
            norm: layer_norm(path / "LayerNorm", config),
            dropout: Dropout {
                p: config.hidden_dropout_prob,
            },
        }
    }

    fn forward(&self, input: &Tensor, residual: &Tensor, train: bool) -> Result<Tensor> {
        Ok(input
            .apply(&self.dense)
            .apply_t(&self.dropout, train)
            .f_add(residual)?
            .apply(&self.norm))
    }
}

#[derive(Debug)]
struct Layer {
    query: nn::Linear,
    key: nn::Linear,
    value: nn::Linear,
    attention_output: ResidualOutput,
    intermediate: nn::Linear,
    output: ResidualOutput,
}

impl Layer {
    fn new(path: &nn::Path<'_>, config: &BertConfig) -> Self {
        let attention = path / "attention";
        let projections = &attention / "self";
        let dim = config.hidden_size;
        Self {
            query: linear(&projections / "query", dim, dim, config),
            key: linear(&projections / "key", dim, dim, config),
            value: linear(&projections / "value", dim, dim, config),
            attention_output: ResidualOutput::new(&(&attention / "output"), dim, config),
            intermediate: linear(
                path / "intermediate" / "dense",
                dim,
                config.intermediate_size,
                config,
            ),
            output: ResidualOutput::new(&(path / "output"), config.intermediate_size, config),
        }
    }

    fn forward(
        &self,
        input: &Tensor,
        mask: Option<&Tensor>,
        config: &BertConfig,
        train: bool,
    ) -> Result<Tensor> {
        let (batch, tokens, width) = input.size3()?;
        let heads = config.num_attention_heads;
        let project = |layer: &nn::Linear| -> Result<Tensor> {
            Ok(input
                .apply(layer)
                .f_reshape([batch, tokens, heads, width / heads])?
                .f_transpose(1, 2)?)
        };
        let attended = scaled_dot_product_attention(
            &project(&self.query)?,
            &project(&self.key)?,
            &project(&self.value)?,
            SdpaOptions {
                mask,
                dropout_p: if train {
                    config.attention_probs_dropout_prob
                } else {
                    0.0
                },
                ..Default::default()
            },
        )?
        .f_transpose(1, 2)?
        .f_reshape([batch, tokens, width])?;
        let hidden = self.attention_output.forward(&attended, input, train)?;
        let intermediate = hidden.apply(&self.intermediate);
        let activated = activate(&intermediate, config);
        self.output.forward(&activated, &hidden, train)
    }
}

#[derive(Debug)]
pub struct BertOutput {
    pub last_hidden_state: Tensor,
    /// Dense + tanh projection of the first token, when the pooler is enabled.
    pub pooler_output: Option<Tensor>,
}

#[derive(Debug)]
pub struct BertModel {
    config: BertConfig,
    embeddings: Embeddings,
    layers: Vec<Layer>,
    pooler: Option<nn::Linear>,
}

impl BertModel {
    pub fn new(path: &nn::Path<'_>, config: BertConfig) -> Result<Self> {
        Self::new_with_pooling(path, config, true)
    }

    pub fn new_with_pooling(
        path: &nn::Path<'_>,
        config: BertConfig,
        add_pooling_layer: bool,
    ) -> Result<Self> {
        config.validate()?;
        let embeddings = Embeddings::new(&(path / "embeddings"), &config)?;
        let encoder = path / "encoder" / "layer";
        let layers = (0..config.num_hidden_layers)
            .map(|index| Layer::new(&(&encoder / index), &config))
            .collect();
        let pooler = add_pooling_layer.then(|| {
            linear(
                path / "pooler" / "dense",
                config.hidden_size,
                config.hidden_size,
                &config,
            )
        });
        Ok(Self {
            config,
            embeddings,
            layers,
            pooler,
        })
    }

    pub fn config(&self) -> &BertConfig {
        &self.config
    }

    /// Loads a local single-file or sharded SafeTensors snapshot.
    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        let directory = directory.as_ref();
        let config = BertConfig::from_json_file(directory.join("config.json"))?;
        let vars = nn::VarStore::new(device);
        let model = Self::new(&vars.root(), config)?;
        load_safetensors(directory, &vars, backbone_checkpoint_alias)?;
        Ok((vars, model))
    }

    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<BertOutput> {
        self.forward_with_options(input_ids, BertForwardOptions::default(), train)
    }

    /// Inputs are [batch, sequence]. A nonzero attention-mask entry allows
    /// attention to that key. With no mask, every input token is visible.
    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: BertForwardOptions<'_>,
        train: bool,
    ) -> Result<BertOutput> {
        let hidden = self.forward_hidden(input_ids, options, train)?;
        let pooler_output = self
            .pooler
            .as_ref()
            .map(|pooler| -> Result<_> { Ok(hidden.f_select(1, 0)?.apply(pooler).apply(&Tanh)) })
            .transpose()?;
        Ok(BertOutput {
            last_hidden_state: hidden,
            pooler_output,
        })
    }

    fn forward_hidden(
        &self,
        input_ids: &Tensor,
        options: BertForwardOptions<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let (batch, seq) = input_ids.size2()?;
        let device = self.embeddings.word.ws.device();
        ensure!(
            batch > 0 && seq > 0 && seq <= self.config.max_position_embeddings,
            "input must fit BERT context"
        );
        ensure!(
            input_ids.device() == device && matches!(input_ids.f_kind()?, Kind::Int64 | Kind::Int),
            "BERT input_ids must be integer indices on the model device"
        );
        let index = |ids: &Tensor, name: &str| -> Result<Tensor> {
            let (rows, len) = ids.size2()?;
            ensure!(
                (rows == 1 || rows == batch)
                    && len == seq
                    && ids.device() == device
                    && matches!(ids.f_kind()?, Kind::Int64 | Kind::Int),
                "{name} must be integer [1, {seq}] or [{batch}, {seq}] on the model device"
            );
            Ok(ids.shallow_clone())
        };
        let positions = match options.position_ids {
            Some(ids) => index(ids, "position_ids")?,
            None => Tensor::f_arange(seq, (Kind::Int64, device))?.f_unsqueeze(0)?,
        };
        let types = match options.token_type_ids {
            Some(ids) => index(ids, "token_type_ids")?,
            None => Tensor::f_zeros([1, seq], (Kind::Int64, device))?,
        };
        let mask = options
            .attention_mask
            .map(|mask| -> Result<Tensor> {
                ensure!(
                    mask.device() == device,
                    "attention_mask must be on the model device"
                );
                let mask = mask.f_ne(0)?;
                match mask.size().as_slice() {
                    [b, s] if (*b == 1 || *b == batch) && *s == seq => {
                        Ok(mask.f_reshape([*b, 1, 1, seq])?)
                    }
                    [b, q, s] if (*b == 1 || *b == batch) && *q == seq && *s == seq => {
                        Ok(mask.f_unsqueeze(1)?)
                    }
                    _ => anyhow::bail!(
                        "BERT attention_mask must have shape [batch, seq] or [batch, seq, seq]"
                    ),
                }
            })
            .transpose()?;
        let mut hidden = self
            .embeddings
            .forward(input_ids, &positions, &types, train)?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, mask.as_ref(), &self.config, train)?;
        }
        Ok(hidden)
    }
}

pub(super) fn backbone_checkpoint_alias(name: &str) -> Option<String> {
    Some(format!("bert.{name}"))
}

impl BaseModel for BertModel {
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
