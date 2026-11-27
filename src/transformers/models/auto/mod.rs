//! Hugging Face-style model factories for local configurations and weights.

use std::{any::TypeId, collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tch::{Device, nn};

pub(crate) mod checkpoint;
pub mod configuration_auto;
pub mod modeling_auto;

pub use configuration_auto::{AutoConfig, ModelConfig};
pub use modeling_auto::{
    AutoModel, AutoModelForCausalLm, BaseModel, BaseModelOutput, CausalLanguageModel,
    CausalLmInputs, CausalLmOutput, ModelInputs,
};

use super::bert::{BertConfig, BertModel, backbone_checkpoint_alias as bert_checkpoint_alias};
use super::gpt2::{
    Gpt2Config, Gpt2LmHeadModel, Gpt2Model, backbone_checkpoint_alias, lm_checkpoint_alias,
};
use checkpoint::{CheckpointAlias, load_safetensors, no_alias};

struct ConfigEntry {
    ty: TypeId,
    decode: fn(Value) -> Result<AutoConfig>,
}

type BuildModel<M> = dyn Fn(&nn::Path<'_>, &AutoConfig) -> Result<Box<M>> + Send + Sync;

struct Factory<M: ?Sized> {
    build: Box<BuildModel<M>>,
    alias: CheckpointAlias,
}

/// An instance-owned mapping of model types to typed configurations and task
/// factories. Register a configuration before its model factories.
pub struct AutoRegistry {
    configs: HashMap<&'static str, ConfigEntry>,
    models: HashMap<&'static str, Factory<dyn BaseModel>>,
    causal_lms: HashMap<&'static str, Factory<dyn CausalLanguageModel>>,
}

impl Default for AutoRegistry {
    fn default() -> Self {
        let mut registry = Self::empty();
        registry
            .register_config::<BertConfig>()
            .expect("register BERT configuration");
        registry
            .register_model::<BertConfig, BertModel>(BertModel::new, Some(bert_checkpoint_alias))
            .expect("register BERT backbone");
        registry
            .register_config::<Gpt2Config>()
            .expect("register GPT-2 configuration");
        registry
            .register_model::<Gpt2Config, Gpt2Model>(
                Gpt2Model::new,
                Some(backbone_checkpoint_alias),
            )
            .expect("register GPT-2 backbone");
        registry
            .register_causal_lm::<Gpt2Config, Gpt2LmHeadModel>(
                Gpt2LmHeadModel::new,
                Some(lm_checkpoint_alias),
            )
            .expect("register GPT-2 causal LM");
        registry
    }
}

impl AutoRegistry {
    pub fn empty() -> Self {
        Self {
            configs: HashMap::new(),
            models: HashMap::new(),
            causal_lms: HashMap::new(),
        }
    }

    pub fn register_config<C: ModelConfig>(&mut self) -> Result<()> {
        let name = C::MODEL_TYPE;
        ensure!(
            !name.is_empty() && !self.configs.contains_key(name),
            "invalid or duplicate config registration {name:?}"
        );
        self.configs.insert(
            name,
            ConfigEntry {
                ty: TypeId::of::<C>(),
                decode: AutoConfig::parse::<C>,
            },
        );
        Ok(())
    }

    pub fn register_model<C: ModelConfig + Clone, M: BaseModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        ensure!(
            !self.models.contains_key(C::MODEL_TYPE),
            "duplicate backbone registration for {}",
            C::MODEL_TYPE
        );
        self.models.insert(
            C::MODEL_TYPE,
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        );
        Ok(())
    }

    pub fn register_causal_lm<C: ModelConfig + Clone, M: CausalLanguageModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        ensure!(
            !self.causal_lms.contains_key(C::MODEL_TYPE),
            "duplicate causal-LM registration for {}",
            C::MODEL_TYPE
        );
        self.causal_lms.insert(
            C::MODEL_TYPE,
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        );
        Ok(())
    }

    fn validate_registration<C: ModelConfig>(&self) -> Result<()> {
        ensure!(
            self.configs
                .get(C::MODEL_TYPE)
                .is_some_and(|entry| entry.ty == TypeId::of::<C>()),
            "register the configuration type for {} before its factories",
            C::MODEL_TYPE
        );
        Ok(())
    }

    pub fn load_config(&self, path: impl AsRef<Path>) -> Result<AutoConfig> {
        let path = path.as_ref();
        self.config_from_json(configuration_auto::read_config(path)?)
            .with_context(|| format!("loading configuration from {}", path.display()))
    }

    pub fn config_from_json(&self, raw: Value) -> Result<AutoConfig> {
        let name = configuration_auto::model_type(&raw)?;
        let entry = self
            .configs
            .get(name)
            .with_context(|| format!("unknown model_type {name:?}"))?;
        (entry.decode)(raw)
    }

    pub fn build_model(&self, path: &nn::Path<'_>, config: &AutoConfig) -> Result<AutoModel> {
        let entry = factory(&self.models, config, "backbone")?;
        Ok(AutoModel {
            config: config.clone(),
            model: (entry.build)(path, config)?,
        })
    }

    pub fn build_causal_lm(
        &self,
        path: &nn::Path<'_>,
        config: &AutoConfig,
    ) -> Result<AutoModelForCausalLm> {
        let entry = factory(&self.causal_lms, config, "causal LM")?;
        Ok(AutoModelForCausalLm {
            config: config.clone(),
            model: (entry.build)(path, config)?,
        })
    }

    pub fn load_model(
        &self,
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, AutoModel)> {
        let directory = directory.as_ref();
        let config = self.load_config(directory.join("config.json"))?;
        let entry = factory(&self.models, &config, "backbone")?;
        let vars = nn::VarStore::new(device);
        let model = (entry.build)(&vars.root(), &config)?;
        load_safetensors(directory, &vars, entry.alias)?;
        Ok((vars, AutoModel { config, model }))
    }

    pub fn load_causal_lm(
        &self,
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, AutoModelForCausalLm)> {
        let directory = directory.as_ref();
        let config = self.load_config(directory.join("config.json"))?;
        let entry = factory(&self.causal_lms, &config, "causal LM")?;
        let vars = nn::VarStore::new(device);
        let model = (entry.build)(&vars.root(), &config)?;
        load_safetensors(directory, &vars, entry.alias)?;
        Ok((vars, AutoModelForCausalLm { config, model }))
    }
}

fn typed<C: ModelConfig>(config: &AutoConfig) -> Result<&C> {
    config
        .downcast_ref::<C>()
        .with_context(|| format!("expected typed configuration {}", C::MODEL_TYPE))
}

fn factory<'a, M: ?Sized>(
    registry: &'a HashMap<&'static str, Factory<M>>,
    config: &AutoConfig,
    task: &str,
) -> Result<&'a Factory<M>> {
    registry
        .get(config.model_type())
        .with_context(|| format!("no {task} factory for model_type {:?}", config.model_type()))
}

#[cfg(test)]
mod tests;
