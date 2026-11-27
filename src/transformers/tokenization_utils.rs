//! Shared tokenizer metadata helpers.

use anyhow::anyhow;
use serde_json::Value;

fn named_token<'a>(meta: &'a Value, key: &str) -> Option<&'a str> {
    let value = meta.get(key)?;
    value.as_str().or_else(|| value.get("content")?.as_str())
}

pub(crate) fn tokenizer_error(error: tokenizers::Error) -> anyhow::Error {
    anyhow!("{error}")
}

pub(crate) fn special_token<'a>(
    settings: &'a Value,
    specials: &'a Value,
    key: &str,
) -> Option<&'a str> {
    named_token(settings, key).or_else(|| named_token(specials, key))
}
