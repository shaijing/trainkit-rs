//! WordPiece tokenizer for BERT-family legacy vocabularies.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;
use tokenizers::{
    AddedToken, Tokenizer, decoders::wordpiece, models::wordpiece::WordPiece,
    normalizers::bert::BertNormalizer, pre_tokenizers::bert::BertPreTokenizer,
    processors::bert::BertProcessing,
};

use crate::transformers::tokenization_utils::{TokenizerFamily, special_token, tokenizer_error};

pub(in crate::transformers::models) const FAMILY: TokenizerFamily = TokenizerFamily {
    class: "BertTokenizer",
    model_types: &["bert", "distilbert", "electra", "convbert", "layoutlm"],
    assets: &["vocab.txt"],
    default_pad_token: Some("[PAD]"),
    load: |directory, settings, specials| {
        from_vocab(directory.join("vocab.txt"), settings, specials)
    },
};

/// Builds the BERT tokenizer from `vocab.txt` and optional JSON metadata.
pub fn from_vocab(
    vocab: impl AsRef<Path>,
    settings: &Value,
    specials: &Value,
) -> Result<Tokenizer> {
    let vocab = vocab.as_ref();
    let token = |key| special_token(settings, specials, key);
    let named = |key, default: &'static str| token(key).unwrap_or(default);
    let unk = named("unk_token", "[UNK]");
    let mut tokenizer = Tokenizer::new(
        WordPiece::from_file(vocab.to_str().context("BERT vocab path must be UTF-8")?)
            .unk_token(unk.to_owned())
            .build()
            .map_err(tokenizer_error)?,
    );
    tokenizer
        .with_normalizer(Some(BertNormalizer::new(
            settings
                .get("clean_text")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            settings
                .get("tokenize_chinese_chars")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            settings.get("strip_accents").and_then(Value::as_bool),
            settings
                .get("do_lower_case")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        )))
        .map_err(tokenizer_error)?;
    tokenizer.with_pre_tokenizer(Some(BertPreTokenizer));
    tokenizer.with_decoder(Some(wordpiece::WordPiece::default()));

    let sep = named("sep_token", "[SEP]");
    let cls = named("cls_token", "[CLS]");
    let special = [
        unk,
        sep,
        cls,
        named("pad_token", "[PAD]"),
        named("mask_token", "[MASK]"),
    ];
    let added: Vec<_> = special
        .into_iter()
        .filter(|name| tokenizer.token_to_id(name).is_some())
        .map(|name| AddedToken::from(name, true))
        .collect();
    tokenizer
        .add_special_tokens(added)
        .map_err(tokenizer_error)?;
    let lookup = |name: &str| -> Result<_> {
        Ok((
            name.to_owned(),
            tokenizer
                .token_to_id(name)
                .with_context(|| format!("missing BERT token {name:?}"))?,
        ))
    };
    let processor = BertProcessing::new(lookup(sep)?, lookup(cls)?);
    tokenizer.with_post_processor(Some(processor));
    Ok(tokenizer)
}
