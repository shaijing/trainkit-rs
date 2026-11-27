//! Byte-level BPE tokenizer for GPT-2-family legacy vocabularies.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;
use tokenizers::{AddedToken, Tokenizer, pre_tokenizers::byte_level::ByteLevel};

use crate::transformers::tokenization_utils::{TokenizerFamily, special_token, tokenizer_error};

pub(in crate::transformers::models) const FAMILY: TokenizerFamily = TokenizerFamily {
    class: "GPT2Tokenizer",
    model_types: &["gpt2", "gpt_neo", "gptj", "codegen", "opt", "phi"],
    assets: &["vocab.json", "merges.txt"],
    default_pad_token: None,
    load: |directory, settings, specials| {
        from_vocab_and_merges(
            directory.join("vocab.json"),
            directory.join("merges.txt"),
            settings,
            specials,
        )
    },
};

/// Builds the GPT-2 tokenizer from `vocab.json`, `merges.txt` and optional metadata.
pub fn from_vocab_and_merges(
    vocab: impl AsRef<Path>,
    merges: impl AsRef<Path>,
    settings: &Value,
    specials: &Value,
) -> Result<Tokenizer> {
    let vocab = vocab.as_ref();
    let merges = merges.as_ref();
    let token = |key| special_token(settings, specials, key);
    let model = tokenizers::models::bpe::BPE::from_file(
        vocab.to_str().context("GPT-2 vocab path must be UTF-8")?,
        merges.to_str().context("GPT-2 merges path must be UTF-8")?,
    )
    .unk_token(token("unk_token").unwrap_or("<|endoftext|>").into())
    .build()
    .map_err(tokenizer_error)?;
    let mut tokenizer = Tokenizer::new(model);
    let prefix = settings
        .get("add_prefix_space")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(prefix, true, true)));
    tokenizer.with_decoder(Some(ByteLevel::default()));
    let tokens = ["bos_token", "eos_token", "unk_token", "pad_token"];
    let added: Vec<_> = tokens
        .into_iter()
        .filter_map(|key| token(key).or_else(|| (key != "pad_token").then_some("<|endoftext|>")))
        .filter(|name| tokenizer.token_to_id(name).is_some())
        .map(|name| AddedToken::from(name, true))
        .collect();
    tokenizer
        .add_special_tokens(added)
        .map_err(tokenizer_error)?;
    if settings.get("add_bos_token").and_then(Value::as_bool) == Some(true) {
        let bos = token("bos_token").unwrap_or("<|endoftext|>");
        let id = tokenizer
            .token_to_id(bos)
            .context("missing GPT-2 BOS token")?;
        let processor = tokenizers::processors::template::TemplateProcessing::builder()
            .try_single(format!("{bos} $A"))
            .map_err(anyhow::Error::msg)?
            .try_pair(format!("{bos} $A {bos}:1 $B:1"))
            .map_err(anyhow::Error::msg)?
            .special_tokens(vec![(bos, id)])
            .build()?;
        tokenizer.with_post_processor(Some(processor));
    }
    Ok(tokenizer)
}
