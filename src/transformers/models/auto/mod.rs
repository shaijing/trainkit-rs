//! Hugging Face-style model factories for local configurations and weights.

use std::{any::TypeId, collections::HashMap, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use tch::{Device, Kind, nn};

pub(crate) mod checkpoint;
pub mod configuration_auto;
pub mod modeling_auto;
pub mod snapshot;
pub mod tokenization_auto;
mod tokenizer_registry;

pub use configuration_auto::{AutoConfig, ModelConfig};
pub use modeling_auto::*;
pub use snapshot::{HubSnapshot, ModelSource, ResolvedSnapshot, SnapshotAssets};
pub use tokenization_auto::{AutoTokenizer, TokenizerBatch, TokenizerOptions, TokenizerPadding};
pub use tokenizer_registry::{
    TOKENIZER_MAPPING_NAMES, TokenizerLoader, TokenizerRegistration, TokenizerRegistry,
};

use super::bert::{
    BertConfig, BertForMaskedLm, BertForQuestionAnswering, BertForSequenceClassification,
    BertForTokenClassification, BertModel, backbone_checkpoint_alias as bert_checkpoint_alias,
    masked_lm_checkpoint_alias, sequence_classifier_checkpoint_alias,
};
use super::gpt2::{
    Gpt2Config, Gpt2LmHeadModel, Gpt2Model, backbone_checkpoint_alias, lm_checkpoint_alias,
};
use checkpoint::{Checkpoint, dtype_kind, no_alias};
pub use checkpoint::{
    CheckpointAlias, CheckpointLoadError, LoadingInfo, LoadingPolicy, WeightMismatch,
    save_pretrained, save_pretrained_with_tokenizer,
};

type ConfigOverrides = Map<String, Value>;

struct ConfigEntry {
    ty: TypeId,
    decode: fn(Value, ConfigOverrides) -> Result<(AutoConfig, ConfigOverrides)>,
}

type BuildModel<M> = dyn Fn(&nn::Path<'_>, &AutoConfig) -> Result<Box<M>> + Send + Sync;

struct Factory<M: ?Sized> {
    build: Box<BuildModel<M>>,
    alias: CheckpointAlias,
    head_prefixes: &'static [&'static str],
}

type FactoryMap<M> = HashMap<&'static str, Vec<(Option<&'static str>, Factory<M>)>>;

/// An instance-owned mapping of model types to typed configurations and task
/// factories. Register a configuration before its model factories.
pub struct AutoRegistry {
    configs: HashMap<&'static str, ConfigEntry>,
    models: FactoryMap<dyn BaseModel>,
    causal_lms: FactoryMap<dyn CausalLanguageModel>,
    masked_lms: FactoryMap<dyn MaskedLanguageModel>,
    sequence_classifiers: FactoryMap<dyn SequenceClassificationModel>,
    token_classifiers: FactoryMap<dyn TokenClassificationModel>,
    question_answerers: FactoryMap<dyn QuestionAnsweringModel>,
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
            .register_masked_lm_architecture::<BertConfig, BertForMaskedLm>(
                None,
                BertForMaskedLm::new,
                Some(masked_lm_checkpoint_alias),
                &["cls.predictions."],
            )
            .expect("register BERT masked LM");
        registry
            .register_sequence_classification_architecture::<BertConfig, BertForSequenceClassification>(None,
                BertForSequenceClassification::new,
                Some(sequence_classifier_checkpoint_alias),
            &["classifier."])
            .expect("register BERT sequence classifier");
        registry
            .register_token_classification_architecture::<BertConfig, BertForTokenClassification>(
                None,
                BertForTokenClassification::new,
                Some(sequence_classifier_checkpoint_alias),
                &["classifier."],
            )
            .expect("register BERT token classifier");
        registry
            .register_question_answering_architecture::<BertConfig, BertForQuestionAnswering>(
                None,
                BertForQuestionAnswering::new,
                Some(sequence_classifier_checkpoint_alias),
                &["qa_outputs."],
            )
            .expect("register BERT question answering");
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
            token_classifiers: HashMap::new(),
            question_answerers: HashMap::new(),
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
        self.register_model_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_model_architecture<C: ModelConfig + Clone, M: BaseModel + 'static>(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.models,
            C::MODEL_TYPE,
            architecture,
            "backbone",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
            },
        )
    }

    pub fn register_causal_lm<C: ModelConfig + Clone, M: CausalLanguageModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.register_causal_lm_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_causal_lm_architecture<
        C: ModelConfig + Clone,
        M: CausalLanguageModel + 'static,
    >(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.causal_lms,
            C::MODEL_TYPE,
            architecture,
            "causal LM",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
            },
        )
    }

    pub fn register_masked_lm<C: ModelConfig + Clone, M: MaskedLanguageModel + 'static>(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.register_masked_lm_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_masked_lm_architecture<
        C: ModelConfig + Clone,
        M: MaskedLanguageModel + 'static,
    >(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.masked_lms,
            C::MODEL_TYPE,
            architecture,
            "masked LM",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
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
        self.register_sequence_classification_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_sequence_classification_architecture<
        C: ModelConfig + Clone,
        M: SequenceClassificationModel + 'static,
    >(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.sequence_classifiers,
            C::MODEL_TYPE,
            architecture,
            "sequence classification",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
            },
        )
    }

    pub fn register_token_classification<
        C: ModelConfig + Clone,
        M: TokenClassificationModel + 'static,
    >(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.register_token_classification_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_token_classification_architecture<
        C: ModelConfig + Clone,
        M: TokenClassificationModel + 'static,
    >(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.token_classifiers,
            C::MODEL_TYPE,
            architecture,
            "token classification",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
            },
        )
    }

    pub fn register_question_answering<
        C: ModelConfig + Clone,
        M: QuestionAnsweringModel + 'static,
    >(
        &mut self,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
    ) -> Result<()> {
        self.register_question_answering_architecture(None, build, alias, &[])
    }

    /// Registers a factory for an `architectures` entry, or a default with `None`.
    pub fn register_question_answering_architecture<
        C: ModelConfig + Clone,
        M: QuestionAnsweringModel + 'static,
    >(
        &mut self,
        architecture: Option<&'static str>,
        build: fn(&nn::Path<'_>, C) -> Result<M>,
        alias: Option<CheckpointAlias>,
        head_prefixes: &'static [&'static str],
    ) -> Result<()> {
        self.validate_registration::<C>()?;
        register_factory(
            &mut self.question_answerers,
            C::MODEL_TYPE,
            architecture,
            "question answering",
            Factory {
                build: Box::new(move |path, config| {
                    Ok(Box::new(build(path, typed::<C>(config)?.clone())?))
                }),
                alias: alias.unwrap_or(no_alias),
                head_prefixes,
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
            loading_info: None,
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
            loading_info: None,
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
            loading_info: None,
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
            loading_info: None,
        })
    }

    pub fn build_token_classification(
        &self,
        path: &nn::Path<'_>,
        config: &AutoConfig,
    ) -> Result<AutoModelForTokenClassification> {
        let entry = factory(&self.token_classifiers, config, "token classification")?;
        Ok(AutoModelForTokenClassification {
            config: config.clone(),
            model: (entry.build)(path, config)?,
            loading_info: None,
        })
    }

    pub fn build_question_answering(
        &self,
        path: &nn::Path<'_>,
        config: &AutoConfig,
    ) -> Result<AutoModelForQuestionAnswering> {
        let entry = factory(&self.question_answerers, config, "question answering")?;
        Ok(AutoModelForQuestionAnswering {
            config: config.clone(),
            model: (entry.build)(path, config)?,
            loading_info: None,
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
        let (vars, config, model, info) =
            self.load_task(directory.as_ref(), options, &self.models, "backbone")?;
        Ok((
            vars,
            AutoModel {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    pub fn load_causal_lm_with_options(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForCausalLm)> {
        let (vars, config, model, info) =
            self.load_task(directory.as_ref(), options, &self.causal_lms, "causal LM")?;
        Ok((
            vars,
            AutoModelForCausalLm {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    pub fn load_masked_lm(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForMaskedLm)> {
        let (vars, config, model, info) =
            self.load_task(directory.as_ref(), options, &self.masked_lms, "masked LM")?;
        Ok((
            vars,
            AutoModelForMaskedLm {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    pub fn load_sequence_classification(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForSequenceClassification)> {
        let (vars, config, model, info) = self.load_task(
            directory.as_ref(),
            options,
            &self.sequence_classifiers,
            "sequence classification",
        )?;
        Ok((
            vars,
            AutoModelForSequenceClassification {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    pub fn load_token_classification(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForTokenClassification)> {
        let (vars, config, model, info) = self.load_task(
            directory.as_ref(),
            options,
            &self.token_classifiers,
            "token classification",
        )?;
        Ok((
            vars,
            AutoModelForTokenClassification {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    pub fn load_question_answering(
        &self,
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, AutoModelForQuestionAnswering)> {
        let (vars, config, model, info) = self.load_task(
            directory.as_ref(),
            options,
            &self.question_answerers,
            "question answering",
        )?;
        Ok((
            vars,
            AutoModelForQuestionAnswering {
                config,
                model,
                loading_info: Some(info),
            },
        ))
    }

    fn load_task<M: ?Sized>(
        &self,
        directory: &Path,
        options: AutoLoadOptions,
        registry: &FactoryMap<M>,
        task: &str,
    ) -> Result<(nn::VarStore, AutoConfig, Box<M>, LoadingInfo)> {
        let (config, unused) = self
            .load_config_with_overrides(directory.join("config.json"), options.config_overrides)?;
        ensure!(
            unused.is_empty(),
            "unused config overrides: {:?}",
            unused.keys().collect::<Vec<_>>()
        );
        let entry = factory(registry, &config, task)?;
        let checkpoint = Checkpoint::open(directory)?;
        let mut vars = nn::VarStore::new(options.device);
        let kind = options.kind.or_else(|| {
            options
                .auto_dtype
                .then(|| {
                    let raw = config.as_json();
                    raw.get("dtype")
                        .and_then(Value::as_str)
                        .or_else(|| raw.get("torch_dtype").and_then(Value::as_str))
                        .and_then(dtype_kind)
                        .or_else(|| checkpoint.float_kind())
                })
                .flatten()
        });
        if let Some(kind) = kind {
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
        let info = checkpoint.load(
            &vars,
            entry.alias,
            options.loading_policy,
            entry.head_prefixes,
        )?;
        Ok((vars, config, model, info))
    }
}

fn register_factory<M: ?Sized>(
    registry: &mut FactoryMap<M>,
    name: &'static str,
    architecture: Option<&'static str>,
    task: &str,
    factory: Factory<M>,
) -> Result<()> {
    ensure!(
        architecture.is_none_or(|name| !name.is_empty()),
        "empty architecture name"
    );
    let entries = registry.entry(name).or_default();
    ensure!(
        !entries
            .iter()
            .any(|(existing, _)| *existing == architecture),
        "duplicate {task} registration for {name} architecture {architecture:?}"
    );
    entries.push((architecture, factory));
    Ok(())
}

fn typed<C: ModelConfig>(config: &AutoConfig) -> Result<&C> {
    config
        .downcast_ref::<C>()
        .with_context(|| format!("expected typed configuration {}", C::MODEL_TYPE))
}

fn factory<'a, M: ?Sized>(
    registry: &'a FactoryMap<M>,
    config: &AutoConfig,
    task: &str,
) -> Result<&'a Factory<M>> {
    let entries = registry
        .get(config.model_type())
        .with_context(|| format!("no {task} factory for model_type {:?}", config.model_type()))?;
    if let Some(architectures) = config
        .as_json()
        .get("architectures")
        .and_then(Value::as_array)
    {
        for candidate in architectures.iter().filter_map(Value::as_str) {
            if let Some((_, entry)) = entries.iter().find(|(name, _)| *name == Some(candidate)) {
                return Ok(entry);
            }
        }
    }
    Ok(&entries
        .iter()
        .find(|(name, _)| name.is_none())
        .unwrap_or(&entries[0])
        .1)
}

#[cfg(test)]
mod tests;
