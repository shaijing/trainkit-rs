//! Dispatch typed configurations using the Hugging Face `model_type` field.

use std::{any::Any, fmt, fs, path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};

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

    pub(super) fn parse<C: ModelConfig>(
        mut raw: Value,
        overrides: Map<String, Value>,
    ) -> Result<(Self, Map<String, Value>)> {
        ensure!(
            !overrides.contains_key("model_type"),
            "model_type cannot be overridden"
        );
        let decode = |raw: Value| {
            serde_json::from_value::<C>(raw)
                .with_context(|| format!("decoding {} configuration", C::MODEL_TYPE))
        };
        if overrides.is_empty() {
            return Ok((Self::from_typed(decode(raw.clone())?, raw)?, overrides));
        }
        let raw_fields = raw
            .as_object_mut()
            .context("model configuration must be an object")?;
        let mut pending = Map::new();
        for (key, value) in overrides {
            if raw_fields.contains_key(&key) {
                raw_fields.insert(key, value);
            } else {
                pending.insert(key, value);
            }
        }
        let defaults = serde_json::to_value(decode(raw.clone())?)?;
        let raw_fields = raw.as_object_mut().expect("validated JSON object");
        let mut unused = Map::new();
        for (key, value) in pending {
            if defaults.get(&key).is_some() {
                raw_fields.insert(key, value);
            } else {
                unused.insert(key, value);
            }
        }
        Ok((Self::from_typed(decode(raw.clone())?, raw)?, unused))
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

    pub fn from_source(source: &super::ModelSource) -> Result<Self> {
        let snapshot = source.resolve(super::SnapshotAssets::Config)?;
        Self::from_pretrained(snapshot.directory)
    }

    /// Builds the registered configuration with the given model type.
    pub fn for_model(model_type: &str, fields: Map<String, Value>) -> Result<Self> {
        AutoRegistry::default().config_for_model(model_type, fields)
    }

    /// Returns the loaded configuration and overrides that were not used.
    pub fn from_pretrained_with_overrides(
        path: impl AsRef<Path>,
        overrides: Map<String, Value>,
    ) -> Result<(Self, Map<String, Value>)> {
        AutoRegistry::default().load_config_with_overrides(path, overrides)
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
