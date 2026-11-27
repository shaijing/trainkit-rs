//! Dispatch typed configurations using the Hugging Face `model_type` field.

use std::{any::Any, fmt, fs, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

use super::AutoRegistry;

/// A configuration registered under its Hugging Face model type.
pub trait ModelConfig: Serialize + DeserializeOwned + fmt::Debug + Send + Sync + 'static {
    const MODEL_TYPE: &'static str;

    fn validate(&self) -> Result<()>;
}

#[derive(Debug, Clone)]
pub struct AutoConfig {
    model_type: String,
    raw: Value,
    typed: Arc<dyn Any + Send + Sync>,
}

impl AutoConfig {
    /// Wraps a typed configuration, including one for a user-registered model.
    pub fn new<C: ModelConfig>(config: C) -> Result<Self> {
        let mut raw = serde_json::to_value(&config)?;
        let object = raw
            .as_object_mut()
            .context("model configuration must serialize as an object")?;
        object
            .entry("model_type")
            .or_insert_with(|| Value::from(C::MODEL_TYPE));
        Self::from_typed(config, raw)
    }

    pub(super) fn parse<C: ModelConfig>(raw: Value) -> Result<Self> {
        let config: C = serde_json::from_value(raw.clone())
            .with_context(|| format!("decoding {} configuration", C::MODEL_TYPE))?;
        Self::from_typed(config, raw)
    }

    fn from_typed<C: ModelConfig>(config: C, raw: Value) -> Result<Self> {
        ensure!(
            model_type(&raw)? == C::MODEL_TYPE,
            "expected model_type {:?}",
            C::MODEL_TYPE
        );
        config
            .validate()
            .with_context(|| format!("validating {} configuration", C::MODEL_TYPE))?;
        Ok(Self {
            model_type: C::MODEL_TYPE.into(),
            raw,
            typed: Arc::new(config),
        })
    }

    /// Loads `config.json` from a local directory or an explicit JSON file.
    pub fn from_pretrained(path: impl AsRef<Path>) -> Result<Self> {
        AutoRegistry::default().load_config(path)
    }

    pub fn model_type(&self) -> &str {
        &self.model_type
    }

    /// Preserves metadata and unknown fields from the original config.
    pub fn as_json(&self) -> &Value {
        &self.raw
    }

    pub fn downcast_ref<C: ModelConfig>(&self) -> Option<&C> {
        self.typed.downcast_ref()
    }
}

pub(super) fn model_type(raw: &Value) -> Result<&str> {
    raw.get("model_type")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .context("config.json requires a nonempty string model_type")
}

pub(super) fn read_config(path: &Path) -> Result<Value> {
    let path = if path.is_dir() {
        path.join("config.json")
    } else {
        path.to_owned()
    };
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}
