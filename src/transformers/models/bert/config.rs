use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::transformers::models::auto::ModelConfig;

/// Configuration of the BERT encoder architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BertConfig {
    pub model_type: String,
    pub vocab_size: i64,
    pub hidden_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub intermediate_size: i64,
    pub hidden_act: String,
    pub hidden_dropout_prob: f64,
    pub attention_probs_dropout_prob: f64,
    pub max_position_embeddings: i64,
    pub type_vocab_size: i64,
    pub initializer_range: f64,
    pub layer_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub classifier_dropout: Option<f64>,
    pub num_labels: Option<i64>,
    pub id2label: Option<BTreeMap<String, String>>,
    pub problem_type: Option<BertProblemType>,
    pub pad_token_id: Option<i64>,
    pub position_embedding_type: String,
    pub is_decoder: bool,
    pub add_cross_attention: bool,
}

impl Default for BertConfig {
    fn default() -> Self {
        Self {
            model_type: "bert".into(),
            vocab_size: 30_522,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            hidden_act: "gelu".into(),
            hidden_dropout_prob: 0.1,
            attention_probs_dropout_prob: 0.1,
            max_position_embeddings: 512,
            type_vocab_size: 2,
            initializer_range: 0.02,
            layer_norm_eps: 1e-12,
            tie_word_embeddings: true,
            classifier_dropout: None,
            num_labels: None,
            id2label: None,
            problem_type: None,
            pad_token_id: Some(0),
            position_embedding_type: "absolute".into(),
            is_decoder: false,
            add_cross_attention: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BertProblemType {
    Regression,
    SingleLabelClassification,
    MultiLabelClassification,
}

impl BertConfig {
    pub fn label_count(&self) -> Result<i64> {
        let count = if let Some(count) = self.num_labels {
            count
        } else if let Some(labels) = &self.id2label {
            i64::try_from(labels.len())?
        } else {
            2
        };
        ensure!(count > 0, "BERT requires at least one label");
        Ok(count)
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let config: Self =
            serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))?;
        config.validate()?;
        Ok(config)
    }
}

impl ModelConfig for BertConfig {
    const MODEL_TYPE: &'static str = "bert";

    fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == Self::MODEL_TYPE,
            "expected a BERT configuration"
        );
        ensure!(
            !self.is_decoder
                && !self.add_cross_attention
                && self.position_embedding_type == "absolute",
            "BERT supports encoder mode with absolute position embeddings"
        );
        ensure!(
            self.vocab_size > 0
                && self.hidden_size > 0
                && self.num_hidden_layers > 0
                && self.num_attention_heads > 0
                && self.hidden_size % self.num_attention_heads == 0
                && self.intermediate_size > 0
                && self.max_position_embeddings > 0
                && self.type_vocab_size > 0,
            "invalid BERT dimensions"
        );
        ensure!(
            self.pad_token_id
                .is_none_or(|id| (0..self.vocab_size).contains(&id)),
            "invalid BERT padding token ID"
        );
        ensure!(
            (0.0..=1.0).contains(&self.hidden_dropout_prob)
                && (0.0..=1.0).contains(&self.attention_probs_dropout_prob),
            "invalid BERT dropout probability"
        );
        ensure!(
            self.initializer_range.is_finite()
                && self.initializer_range >= 0.0
                && self.layer_norm_eps.is_finite()
                && self.layer_norm_eps > 0.0,
            "invalid BERT initialization or normalization configuration"
        );
        ensure!(
            matches!(
                self.hidden_act.as_str(),
                "gelu" | "gelu_new" | "gelu_pytorch_tanh" | "relu" | "silu"
            ),
            "unsupported BERT activation {}",
            self.hidden_act
        );
        ensure!(
            self.classifier_dropout
                .is_none_or(|p| (0.0..=1.0).contains(&p)),
            "invalid BERT classifier dropout"
        );
        self.label_count()?;
        Ok(())
    }
}
