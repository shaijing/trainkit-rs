//! Hugging Face-style model factories for local configurations and weights.

use std::{any::TypeId, collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use tch::{Device, Kind, nn};

pub(crate) mod checkpoint;
pub mod configuration_auto;
pub mod modeling_auto;
pub mod tokenization_auto;

pub use configuration_auto::{AutoConfig, ModelConfig};
pub use modeling_auto::{
    AutoLoadOptions, AutoModel, AutoModelForCausalLm, AutoModelForMaskedLm,
    AutoModelForSequenceClassification, BaseModel, BaseModelOutput, CausalLanguageModel,
    CausalLmInputs, CausalLmOutput, MaskedLanguageModel, MaskedLmInputs, MaskedLmOutput,
    ModelInputs, SequenceClassificationInputs, SequenceClassificationModel,
    SequenceClassificationOutput,
};
pub use tokenization_auto::{AutoTokenizer, TokenizerBatch, TokenizerOptions, TokenizerPadding};

use super::bert::{
    BertConfig, BertForMaskedLm, BertForSequenceClassification, BertModel,
    backbone_checkpoint_alias as bert_checkpoint_alias, masked_lm_checkpoint_alias,
    sequence_classifier_checkpoint_alias,
};
use super::gpt2::{
    Gpt2Config, Gpt2LmHeadModel, Gpt2Model, backbone_checkpoint_alias, lm_checkpoint_alias,
};
pub use checkpoint::CheckpointAlias;
use checkpoint::{load_safetensors, no_alias};

type ConfigOverrides = Map<String, Value>;

struct ConfigEntry {
    ty: TypeId,
    decode: fn(Value, ConfigOverrides) -> Result<(AutoConfig, ConfigOverrides)>,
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
    masked_lms: HashMap<&'static str, Factory<dyn MaskedLanguageModel>>,
    sequence_classifiers: HashMap<&'static str, Factory<dyn SequenceClassificationModel>>,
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
            .register_masked_lm::<BertConfig, BertForMaskedLm>(
                BertForMaskedLm::new,
                Some(masked_lm_checkpoint_alias),
            )
            .expect("register BERT masked LM");
        registry
            .register_sequence_classification::<BertConfig, BertForSequenceClassification>(
                BertForSequenceClassification::new,
                Some(sequence_classifier_checkpoint_alias),
            )
            .expect("register BERT sequence classifier");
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
            masked_lms: HashMap::new(),
            sequence_classifiers: HashMap::new(),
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
        register_factory(
            &mut self.models,
            C::MODEL_TYPE,
            "backbone",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        )
    }

    pub fn register_causal_lm<C: ModelConfig + Clone, M: CausalLanguageModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.causal_lms,
            C::MODEL_TYPE,
            "causal LM",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        )
    }

    pub fn register_masked_lm<C: ModelConfig + Clone, M: MaskedLanguageModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.masked_lms,
            C::MODEL_TYPE,
            "masked LM",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        )
    }

    pub fn register_sequence_classification<
        C: ModelConfig + Clone,
        M: SequenceClassificationModel + 'static,
    >(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.sequence_classifiers,
            C::MODEL_TYPE,
            "sequence classification",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
            },
        )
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
        Ok(self.load_config_with_overrides(path, Map::new())?.0)
    }

    pub fn load_config_with_overrides(
        &self,
        path: impl AsRef<Path>,
        overrides: Map<String, Value>,
    ) -> Result<(AutoConfig, Map<String, Value>)> {
        let path = path.as_ref();
        self.decode_config(configuration_auto::read_config(path)?, overrides)
            .with_context(|| format!("loading configuration from {}", path.display()))
    }

    pub fn config_from_json(&self, raw: Value) -> Result<AutoConfig> {
        Ok(self.decode_config(raw, Map::new())?.0)
    }

    pub fn config_for_model(
        &self,
        name: &str,
        mut fields: Map<String, Value>,
    ) -> Result<AutoConfig> {
        ensure!(
            !fields.contains_key("model_type"),
            "model_type is set by config_for_model"
        );
        fields.insert("model_type".into(), Value::from(name));
        self.config_from_json(Value::Object(fields))
    }

    fn decode_config(
        &self,
        raw: Value,
        overrides: ConfigOverrides,
    ) -> Result<(AutoConfig, ConfigOverrides)> {
        let name = configuration_auto::model_type(&raw)?;
        let entry = self
            .configs
            .get(name)
            .with_context(|| format!("unknown model_type {name:?}"))?;
        (entry.decode)(raw, overrides)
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

    pub fn build_masked_lm(
        &self,
        path: &nn::Path<'_>,
        config: &AutoConfig,
    ) -> Result<AutoModelForMaskedLm> {
        let entry = factory(&self.masked_lms, config, "masked LM")?;
        Ok(AutoModelForMaskedLm {
            config: config.clone(),
            model: (entry.build)(path, config)?,
        })
    }

    pub fn build_sequence_classification(
        &self,
        path: &nn::Path<'_>,
        config: &AutoConfig,
    ) -> Result<AutoModelForSequenceClassification> {
        let entry = factory(
            &self.sequence_classifiers,
            config,
            "sequence classification",
        )?;
        Ok(AutoModelForSequenceClassification {
            config: config.clone(),
            model: (entry.build)(path, config)?,
        })
    }

    pub fn load_model(
        &self,
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, AutoModel)> {
        self.load_model_with_options(directory, AutoLoadOptions::new(device))
    }

    pub fn load_causal_lm(
        &self,
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, AutoModelForCausalLm)> {
        self.load_causal_lm_with_options(directory, AutoLoadOptions::new(device))
    }

    pub fn load_model_with_options(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModel)> {
        let (vars, config, model) =
            self.load_task(directory.as_ref(), options, &self.models, "backbone")?;
        Ok((vars, AutoModel { config, model }))
    }

    pub fn load_causal_lm_with_options(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForCausalLm)> {
        let (vars, config, model) =
            self.load_task(directory.as_ref(), options, &self.causal_lms, "causal LM")?;
        Ok((vars, AutoModelForCausalLm { config, model }))
    }

    pub fn load_masked_lm(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForMaskedLm)> {
        let (vars, config, model) =
            self.load_task(directory.as_ref(), options, &self.masked_lms, "masked LM")?;
        Ok((vars, AutoModelForMaskedLm { config, model }))
    }

    pub fn load_sequence_classification(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForSequenceClassification)> {
        let (vars, config, model) = self.load_task(
            directory.as_ref(),
            options,
            &self.sequence_classifiers,
            "sequence classification",
        )?;
        Ok((vars, AutoModelForSequenceClassification { config, model }))
    }

    fn load_task<M: ?Sized>(
        &self,
        directory: &Path,
        options: AutoLoadOptions,
        registry: &HashMap<&'static str, Factory<M>>,
        task: &str,
    ) -> Result<(nn::VarStore, AutoConfig, Box<M>)> {
        let (config, unused) = self
            .load_config_with_overrides(directory.join("config.json"), options.config_overrides)?;
        ensure!(
            unused.is_empty(),
            "unused config overrides: {:?}",
            unused.keys().collect::<Vec<_>>()
        );
        let entry = factory(registry, &config, task)?;
        let mut vars = nn::VarStore::new(options.device);
        if let Some(kind) = options.kind {
            ensure!(
                matches!(
                    kind,
                    Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16
                ),
                "unsupported pretrained parameter dtype {kind:?}"
            );
            vars.set_kind(kind);
        }
        let model = (entry.build)(&vars.root(), &config)?;
        load_safetensors(directory, &vars, entry.alias)?;
        Ok((vars, config, model))
    }
}

fn register_factory<M: ?Sized>(
    registry: &mut HashMap<&'static str, Factory<M>>,
    name: &'static str,
    task: &str,
    factory: Factory<M>,
) -> Result<()> {
    ensure!(
        !registry.contains_key(name),
        "duplicate {task} registration for {name}"
    );
    registry.insert(name, factory);
    Ok(())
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
