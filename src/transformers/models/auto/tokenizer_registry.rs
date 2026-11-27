//! Model-type mappings and a registry for legacy tokenizer constructors.

use std::{
    collections::HashMap,
    path::{Component, Path},
    sync::OnceLock,
};

use anyhow::{Result, ensure};
use serde_json::Value;
use tokenizers::Tokenizer;

use super::super::{bert::tokenization_bert, gpt2::tokenization_gpt2};

/// Built-in model type to legacy tokenizer class mappings. Serialized
/// tokenizer.json assets can be loaded for model types outside this table.
pub const TOKENIZER_MAPPING_NAMES: &[(&str, &str)] = &[
    ("bert", "BertTokenizer"),
    ("distilbert", "BertTokenizer"),
    ("electra", "BertTokenizer"),
    ("convbert", "BertTokenizer"),
    ("layoutlm", "BertTokenizer"),
    ("gpt2", "GPT2Tokenizer"),
    ("gpt_neo", "GPT2Tokenizer"),
    ("gptj", "GPT2Tokenizer"),
    ("codegen", "GPT2Tokenizer"),
    ("opt", "GPT2Tokenizer"),
    ("phi", "GPT2Tokenizer"),
];

pub type TokenizerLoader = fn(&Path, &Value, &Value) -> Result<Tokenizer>;

/// Legacy vocabulary loader shared by one or more model types.
#[derive(Debug, Clone, Copy)]
pub struct TokenizerRegistration {
    pub class: &'static str,
    /// Paths relative to the local snapshot directory.
    pub assets: &'static [&'static str],
    pub default_pad_token: Option<&'static str>,
    /// Receives the snapshot directory, tokenizer config, and special token map.
    pub load: TokenizerLoader,
}

/// Registry of Rust constructors for snapshots with legacy vocabulary files.
#[derive(Debug, Clone)]
pub struct TokenizerRegistry {
    classes: HashMap<&'static str, TokenizerRegistration>,
    model_types: HashMap<String, TokenizerRegistration>,
}

static BUILTINS: OnceLock<TokenizerRegistry> = OnceLock::new();

pub(super) fn builtin_tokenizers() -> &'static TokenizerRegistry {
    BUILTINS.get_or_init(|| {
        let mut registry = TokenizerRegistry::empty();
        for registration in [tokenization_bert::FAMILY, tokenization_gpt2::FAMILY] {
            registry
                .register(registration)
                .expect("register built-in tokenizer class");
        }
        for &(model_type, class) in TOKENIZER_MAPPING_NAMES {
            registry
                .register_model_type(model_type, class)
                .expect("register built-in tokenizer mapping");
        }
        registry
    })
}

impl Default for TokenizerRegistry {
    fn default() -> Self {
        builtin_tokenizers().clone()
    }
}

impl TokenizerRegistry {
    pub fn empty() -> Self {
        Self {
            classes: HashMap::new(),
            model_types: HashMap::new(),
        }
    }

    pub fn register(&mut self, registration: TokenizerRegistration) -> Result<()> {
        ensure!(
            !registration.class.trim().is_empty(),
            "tokenizer class must not be empty"
        );
        ensure!(
            !registration.assets.is_empty()
                && registration.assets.iter().all(|name| {
                    !name.is_empty()
                        && Path::new(name)
                            .components()
                            .all(|part| matches!(part, Component::Normal(_)))
                }),
            "tokenizer assets must be nonempty, snapshot-relative paths"
        );
        ensure!(
            !self.classes.contains_key(registration.class),
            "duplicate tokenizer class {:?}",
            registration.class
        );
        self.classes.insert(registration.class, registration);
        Ok(())
    }

    /// Adds a model type mapped to a registered class, including a Fast alias.
    pub fn register_model_type(
        &mut self,
        model_type: impl Into<String>,
        class: &str,
    ) -> Result<()> {
        let model_type = model_type.into();
        let registration = self
            .find_class(class)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("unregistered tokenizer class {class:?}"))?;
        ensure!(
            !model_type.trim().is_empty(),
            "model_type must not be empty"
        );
        ensure!(
            !self.model_types.contains_key(&model_type),
            "duplicate tokenizer mapping for {model_type:?}"
        );
        self.model_types.insert(model_type, registration);
        Ok(())
    }

    fn find_class(&self, class: &str) -> Option<&TokenizerRegistration> {
        self.classes
            .get(class)
            .or_else(|| self.classes.get(class.strip_suffix("Fast")?))
    }

    pub(super) fn lookup(
        &self,
        class: Option<&str>,
        model_type: Option<&str>,
    ) -> Option<&TokenizerRegistration> {
        class
            .and_then(|class| self.find_class(class))
            .or_else(|| self.model_types.get(model_type?))
    }

    pub(super) fn resolve_legacy<'a>(
        &'a self,
        directory: &Path,
        class: Option<&str>,
        model_type: Option<&str>,
        mapped: Option<&'a TokenizerRegistration>,
    ) -> Result<&'a TokenizerRegistration> {
        let present = |family: &TokenizerRegistration| {
            family
                .assets
                .iter()
                .all(|file| directory.join(file).is_file())
        };
        if let Some(family) = mapped {
            ensure!(
                present(family),
                "{} requires {} in {}",
                family.class,
                family.assets.join(", "),
                directory.display()
            );
            return Ok(family);
        }
        if class.is_none() && model_type.is_none() {
            let mut candidates = self.classes.values().filter(|family| present(family));
            if let Some(family) = candidates.next() {
                ensure!(
                    candidates.next().is_none(),
                    "ambiguous legacy tokenizer assets in {}; set tokenizer_class or model_type",
                    directory.display()
                );
                return Ok(family);
            }
        }
        anyhow::bail!(
            "no supported local tokenizer assets in {} for tokenizer_class {class:?} and model_type {model_type:?}",
            directory.display()
        )
    }
}
