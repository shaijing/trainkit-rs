use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::transformers::models::auto::ModelConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttentionType {
    Global,
    Local,
}

pub use crate::transformers::loss::ClassificationProblemType as GptNeoProblemType;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(i64),
    Multiple(Vec<i64>),
}

/// GPT-Neo configuration. An attention entry is a layer pattern and its
/// repetition count, matching Hugging Face's `attention_types` JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GptNeoConfig {
    pub model_type: String,
    pub vocab_size: i64,
    pub max_position_embeddings: i64,
    pub hidden_size: i64,
    #[serde(alias = "num_hidden_layers")]
    pub num_layers: usize,
    #[serde(alias = "num_attention_heads")]
    pub num_heads: i64,
    pub attention_types: Option<Vec<(Vec<AttentionType>, usize)>>,
    pub intermediate_size: Option<i64>,
    pub window_size: i64,
    pub activation_function: String,
    pub resid_dropout: f64,
    pub embed_dropout: f64,
    pub attention_dropout: f64,
    pub classifier_dropout: f64,
    pub layer_norm_epsilon: f64,
    pub initializer_range: f64,
    pub tie_word_embeddings: bool,
    pub use_cache: bool,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<EosTokenIds>,
    pub pad_token_id: Option<i64>,
    pub num_labels: Option<i64>,
    pub id2label: Option<BTreeMap<String, String>>,
    pub problem_type: Option<GptNeoProblemType>,
}

impl Default for GptNeoConfig {
    fn default() -> Self {
        Self {
            model_type: "gpt_neo".into(),
            vocab_size: 50_257,
            max_position_embeddings: 2048,
            hidden_size: 2048,
            num_layers: 24,
            num_heads: 16,
            attention_types: None,
            intermediate_size: None,
            window_size: 256,
            activation_function: "gelu_new".into(),
            resid_dropout: 0.0,
            embed_dropout: 0.0,
            attention_dropout: 0.0,
            classifier_dropout: 0.1,
            layer_norm_epsilon: 1e-5,
            initializer_range: 0.02,
            tie_word_embeddings: true,
            use_cache: true,
            bos_token_id: Some(50_256),
            eos_token_id: Some(EosTokenIds::Single(50_256)),
            pad_token_id: None,
            num_labels: None,
            id2label: None,
            problem_type: None,
        }
    }
}

impl GptNeoConfig {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let cfg: Self =
            serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn attention_layers(&self) -> Result<Vec<AttentionType>> {
        let defaults = [(vec![AttentionType::Global, AttentionType::Local], 12)];
        let patterns = self.attention_types.as_deref().unwrap_or(&defaults);
        let mut total = 0usize;
        for (pattern, count) in patterns {
            ensure!(!pattern.is_empty(), "GPT-Neo attention pattern is empty");
            total = pattern
                .len()
                .checked_mul(*count)
                .and_then(|n| total.checked_add(n))
                .context("GPT-Neo attention layer count overflow")?;
        }
        ensure!(
            total == self.num_layers,
            "GPT-Neo attention_types configures {total} layers, expected {}",
            self.num_layers
        );
        let mut layers = Vec::new();
        layers.try_reserve_exact(total)?;
        for (pattern, count) in patterns {
            for _ in 0..*count {
                layers.extend_from_slice(pattern);
            }
        }
        Ok(layers)
    }

    pub fn label_count(&self) -> Result<i64> {
        let count = match (self.num_labels, &self.id2label) {
            (Some(count), _) => count,
            (None, Some(labels)) => i64::try_from(labels.len())?,
            _ => 2,
        };
        ensure!(count > 0, "GPT-Neo requires at least one label");
        Ok(count)
    }
}

impl ModelConfig for GptNeoConfig {
    const MODEL_TYPE: &'static str = "gpt_neo";

    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == Self::MODEL_TYPE,
            "expected a GPT-Neo configuration"
        );
        ensure!(
            self.hidden_size > 0
                && self.hidden_size <= i64::MAX / 4
                && self.num_heads > 0
                && self.hidden_size % self.num_heads == 0
                && self.vocab_size > 0
                && self.max_position_embeddings > 0
                && self.num_layers > 0
                && self.window_size > 0
                && self.intermediate_size.is_none_or(|size| size > 0),
            "invalid GPT-Neo dimensions"
        );
        for rate in [
            self.resid_dropout,
            self.embed_dropout,
            self.attention_dropout,
            self.classifier_dropout,
        ] {
            ensure!(
                (0.0..=1.0).contains(&rate),
                "invalid GPT-Neo dropout probability"
            );
        }
        ensure!(
            self.layer_norm_epsilon.is_finite()
                && self.layer_norm_epsilon > 0.0
                && self.initializer_range.is_finite()
                && self.initializer_range >= 0.0,
            "invalid GPT-Neo normalization or initialization"
        );
        ensure!(
            matches!(
                self.activation_function.as_str(),
                "gelu" | "gelu_new" | "gelu_pytorch_tanh" | "relu" | "silu"
            ),
            "unsupported GPT-Neo activation {}",
            self.activation_function
        );
        ensure!(
            self.pad_token_id
                .is_none_or(|id| (0..self.vocab_size).contains(&id)),
            "invalid GPT-Neo padding token ID"
        );
        self.attention_layers()?;
        self.label_count()?;
        Ok(())
    }
}
