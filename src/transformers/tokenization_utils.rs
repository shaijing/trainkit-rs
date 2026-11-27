//! Shared legacy tokenizer metadata and factory types.

use std::path::Path;

use anyhow::{Result, anyhow};
use serde_json::Value;
use tokenizers::Tokenizer;

fn named_token<'a>(meta: &'a Value, key: &str) -> Option<&'a str> {
    let value = meta.get(key)?;
    value.as_str().or_else(|| value.get("content")?.as_str())
}

pub(crate) fn tokenizer_error(error: tokenizers::Error) -> anyhow::Error {
    anyhow!("{error}")
}

/// Metadata and loader for a family of legacy tokenizer files.
pub(crate) struct TokenizerFamily {
    pub class: &'static str,
    pub model_types: &'static [&'static str],
    pub assets: &'static [&'static str],
    pub default_pad_token: Option<&'static str>,
    pub load: fn(&Path, &Value, &Value) -> Result<Tokenizer>,
}

pub(crate) fn special_token<'a>(
    settings: &'a Value,
    specials: &'a Value,
    key: &str,
) -> Option<&'a str> {
    named_token(settings, key).or_else(|| named_token(specials, key))
}
