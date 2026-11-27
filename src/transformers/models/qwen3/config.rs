use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::transformers::{loss::ClassificationProblemType, models::auto::ModelConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionType {
    FullAttention,
    SlidingAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type", alias = "type")]
    pub rope_type: String,
    pub rope_theta: Option<f64>,
    pub factor: Option<f64>,
    pub partial_rotary_factor: Option<f64>,
}

fn default_rope_type() -> String {
    "default".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(i64),
    Multiple(Vec<i64>),
}

/// Configuration of the dense Qwen3 text model.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Qwen3Config {
    pub model_type: String,
    pub vocab_size: i64,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub num_key_value_heads: Option<i64>,
    pub head_dim: Option<i64>,
    pub hidden_act: String,
    pub max_position_embeddings: i64,
    pub initializer_range: f64,
    pub rms_norm_eps: f64,
    pub use_cache: bool,
    pub tie_word_embeddings: bool,
    /// Legacy config field, used when rope_parameters has no theta.
    pub rope_theta: f64,
    pub rope_parameters: Option<RopeParameters>,
    pub rope_scaling: Option<RopeParameters>,
    pub attention_bias: bool,
    pub use_sliding_window: bool,
    pub sliding_window: Option<i64>,
    pub max_window_layers: usize,
    pub layer_types: Option<Vec<AttentionType>>,
    pub attention_dropout: f64,
    pub pad_token_id: Option<i64>,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<EosTokenIds>,
    pub num_labels: Option<i64>,
    pub id2label: Option<BTreeMap<String, String>>,
    pub classifier_dropout: Option<f64>,
    pub hidden_dropout: Option<f64>,
    pub token_classification_bias: bool,
    pub problem_type: Option<ClassificationProblemType>,
}

impl Default for Qwen3Config {
    fn default() -> Self {
        Self {
            model_type: "qwen3".into(),
            vocab_size: 151_936,
            hidden_size: 4096,
            intermediate_size: 22_016,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: Some(32),
            head_dim: Some(128),
            hidden_act: "silu".into(),
            max_position_embeddings: 32_768,
            initializer_range: 0.02,
            rms_norm_eps: 1e-6,
            use_cache: true,
            tie_word_embeddings: false,
            rope_theta: 10_000.0,
            rope_parameters: None,
            rope_scaling: None,
            attention_bias: false,
            use_sliding_window: false,
            sliding_window: Some(4096),
            max_window_layers: 28,
            layer_types: None,
            attention_dropout: 0.0,
            pad_token_id: None,
            bos_token_id: None,
            eos_token_id: None,
            num_labels: None,
            id2label: None,
            classifier_dropout: None,
            hidden_dropout: None,
            token_classification_bias: true,
            problem_type: None,
        }
    }
}

impl Qwen3Config {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let config: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    pub(super) fn head_width(&self) -> i64 {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }

    pub(super) fn kv_heads(&self) -> i64 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub(super) fn layer_type(&self, index: usize) -> AttentionType {
        if let Some(types) = &self.layer_types {
            types[index]
        } else if self.use_sliding_window
            && self.sliding_window.is_some()
            && index >= self.max_window_layers
        {
            AttentionType::SlidingAttention
        } else {
            AttentionType::FullAttention
        }
    }

    pub(super) fn rope(&self) -> Result<(f64, f64)> {
        let options = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        let theta = options
            .and_then(|x| x.rope_theta)
            .unwrap_or(self.rope_theta);
        ensure!(
            theta.is_finite() && theta > 0.0,
            "Qwen3 rope_theta must be finite and positive"
        );
        if let Some(options) = options {
            ensure!(
                options
                    .partial_rotary_factor
                    .is_none_or(|value| value == 1.0),
                "Qwen3 requires full-head rotary embeddings"
            );
            match options.rope_type.as_str() {
                "default" => {}
                "linear" => {
                    let factor = options.factor.context("linear RoPE requires a factor")?;
                    ensure!(
                        factor.is_finite() && factor >= 1.0,
                        "invalid linear RoPE factor"
                    );
                    return Ok((theta, factor));
                }
                other => anyhow::bail!("unsupported Qwen3 RoPE type {other:?}"),
            }
        }
        Ok((theta, 1.0))
    }

    pub fn label_count(&self) -> Result<i64> {
        let count = if let Some(count) = self.num_labels {
            count
        } else if let Some(labels) = &self.id2label {
            i64::try_from(labels.len())?
        } else {
            2
        };
        ensure!(count > 0, "Qwen3 requires at least one label");
        Ok(count)
    }
}

impl ModelConfig for Qwen3Config {
    const MODEL_TYPE: &'static str = "qwen3";

    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == Self::MODEL_TYPE,
            "expected a dense Qwen3 configuration"
        );
        ensure!(
            self.vocab_size > 0
                && self.hidden_size > 0
                && self.intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.num_attention_heads > 0
                && self.kv_heads() > 0
                && self.num_attention_heads % self.kv_heads() == 0
                && self.max_position_embeddings > 0,
            "invalid Qwen3 dimensions"
        );
        let head = self.head_width();
        ensure!(
            head > 0 && head % 2 == 0 && self.num_attention_heads.checked_mul(head).is_some(),
            "invalid Qwen3 head_dim"
        );
        ensure!(
            matches!(
                self.hidden_act.as_str(),
                "silu" | "gelu" | "gelu_new" | "relu"
            ),
            "unsupported Qwen3 activation {}",
            self.hidden_act
        );
        ensure!(
            self.pad_token_id
                .is_none_or(|id| (0..self.vocab_size).contains(&id)),
            "invalid Qwen3 padding token ID"
        );
        ensure!(
            self.initializer_range.is_finite()
                && self.initializer_range >= 0.0
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.0,
            "invalid Qwen3 normalization or initialization"
        );
        ensure!(
            (0.0..=1.0).contains(&self.attention_dropout)
                && self
                    .classifier_dropout
                    .or(self.hidden_dropout)
                    .is_none_or(|rate| (0.0..=1.0).contains(&rate)),
            "invalid Qwen3 dropout"
        );
        ensure!(
            self.layer_types
                .as_ref()
                .is_none_or(|types| types.len() == self.num_hidden_layers),
            "Qwen3 layer_types must contain one entry per decoder layer"
        );
        if (0..self.num_hidden_layers)
            .any(|layer| self.layer_type(layer) == AttentionType::SlidingAttention)
        {
            ensure!(
                self.sliding_window.is_some_and(|window| window > 0),
                "sliding Qwen3 layers require a positive sliding_window"
            );
        }
        self.rope()?;
        self.label_count()?;
        Ok(())
    }
}
