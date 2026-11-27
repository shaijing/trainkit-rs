use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Configuration for the decoder-only Hugging Face GPT-2 architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Gpt2Config {
    pub vocab_size: i64,
    pub n_positions: i64,
    pub n_embd: i64,
    pub n_layer: usize,
    pub n_head: i64,
    pub n_inner: Option<i64>,
    pub activation_function: String,
    pub resid_pdrop: f64,
    pub embd_pdrop: f64,
    pub attn_pdrop: f64,
    pub layer_norm_epsilon: f64,
    pub initializer_range: f64,
    pub scale_attn_weights: bool,
    pub scale_attn_by_inverse_layer_idx: bool,
    pub reorder_and_upcast_attn: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<i64>,
    pub pad_token_id: Option<i64>,
    pub model_type: String,
    pub add_cross_attention: bool,
}

impl Default for Gpt2Config {
    fn default() -> Self {
        Self {
            vocab_size: 50_257,
            n_positions: 1024,
            n_embd: 768,
            n_layer: 12,
            n_head: 12,
            n_inner: None,
            activation_function: "gelu_new".into(),
            resid_pdrop: 0.1,
            embd_pdrop: 0.1,
            attn_pdrop: 0.1,
            layer_norm_epsilon: 1e-5,
            initializer_range: 0.02,
            scale_attn_weights: true,
            scale_attn_by_inverse_layer_idx: false,
            reorder_and_upcast_attn: false,
            tie_word_embeddings: true,
            bos_token_id: Some(50_256),
            eos_token_id: Some(50_256),
            pad_token_id: None,
            model_type: "gpt2".into(),
            add_cross_attention: false,
        }
    }
}

impl Gpt2Config {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let config: Self =
            serde_json::from_slice(&data).with_context(|| format!("parsing {}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> Result<()> {
        ensure!(self.model_type == "gpt2", "expected a GPT-2 configuration");
        ensure!(
            !self.add_cross_attention,
            "GPT-2 cross-attention is unsupported"
        );
        ensure!(
            self.vocab_size > 0 && self.n_positions > 0 && self.n_layer > 0,
            "GPT-2 vocabulary, context and layer count must be positive"
        );
        ensure!(
            self.n_embd > 0
                && self.n_embd <= i64::MAX / 4
                && self.n_head > 0
                && self.n_embd % self.n_head == 0
                && self.n_inner.is_none_or(|inner| inner > 0),
            "invalid GPT-2 hidden, head or feed-forward dimensions"
        );
        for rate in [self.resid_pdrop, self.embd_pdrop, self.attn_pdrop] {
            ensure!(
                (0.0..1.0).contains(&rate),
                "invalid GPT-2 dropout probability"
            );
        }
        ensure!(
            self.layer_norm_epsilon.is_finite()
                && self.layer_norm_epsilon > 0.0
                && self.initializer_range.is_finite()
                && self.initializer_range > 0.0,
            "invalid GPT-2 layer norm epsilon or initialization scale"
        );
        ensure!(
            matches!(
                self.activation_function.as_str(),
                "gelu_new" | "gelu_pytorch_tanh" | "gelu" | "relu" | "silu"
            ),
            "unsupported GPT-2 activation: {}",
            self.activation_function
        );
        Ok(())
    }
}

impl crate::transformers::models::auto::ModelConfig for Gpt2Config {
    const MODEL_TYPE: &'static str = "gpt2";

    fn validate(&self) -> Result<()> {
        Gpt2Config::validate(self)
    }
}
