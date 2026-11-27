//! Local tokenizer loading and batched text encoding.

use std::{borrow::Cow, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tch::{Device, Tensor};
use tokenizers::{
    EncodeInput, PaddingParams, PaddingStrategy, PostProcessor, Tokenizer, TruncationParams,
};

use crate::transformers::tokenization_utils::{TokenizerFamily, special_token, tokenizer_error};

use super::super::{bert::tokenization_bert, gpt2::tokenization_gpt2};

#[derive(Debug, Clone, Copy, Default)]
pub enum TokenizerPadding {
    #[default]
    None,
    Longest,
    MaxLength(usize),
}

#[derive(Debug, Clone, Copy)]
pub struct TokenizerOptions {
    pub add_special_tokens: bool,
    pub max_length: Option<usize>,
    pub padding: TokenizerPadding,
}

impl Default for TokenizerOptions {
    fn default() -> Self {
        Self {
            add_special_tokens: true,
            max_length: None,
            padding: TokenizerPadding::None,
        }
    }
}

#[derive(Debug)]
pub struct TokenizerBatch {
    pub input_ids: Tensor,
    pub attention_mask: Tensor,
    pub token_type_ids: Tensor,
}

#[derive(Debug, Clone)]
pub struct AutoTokenizer {
    tokenizer: Tokenizer,
    padding: Option<PaddingParams>,
    truncation: TruncationParams,
}

impl AutoTokenizer {
    /// Loads a local tokenizer.json or constructs BERT WordPiece / GPT-2 BPE
    /// from their original vocabulary files.
    pub fn from_pretrained(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (directory, json) = if path.is_dir() {
            (path, path.join("tokenizer.json"))
        } else {
            (
                path.parent().unwrap_or_else(|| Path::new(".")),
                path.to_owned(),
            )
        };
        let settings = metadata(&directory.join("tokenizer_config.json"))?;
        let specials = metadata(&directory.join("special_tokens_map.json"))?;
        let config = metadata(&directory.join("config.json"))?;
        let token = |key: &str| special_token(&settings, &specials, key);
        let class = settings
            .get("tokenizer_class")
            .and_then(Value::as_str)
            .or_else(|| config.get("tokenizer_class").and_then(Value::as_str));
        let model_type = config.get("model_type").and_then(Value::as_str);
        let mapped = family_for_metadata(class, model_type);
        let (mut tokenizer, family) = if json.is_file() || !path.is_dir() {
            let tokenizer = Tokenizer::from_file(&json)
                .map_err(tokenizer_error)
                .with_context(|| format!("loading {}", json.display()))?;
            (tokenizer, mapped)
        } else {
            let family = resolve_legacy_family(directory, class, model_type, mapped)?;
            let tokenizer = (family.load)(directory, &settings, &specials).with_context(|| {
                format!(
                    "loading {} tokenizer from {}",
                    family.class,
                    directory.display()
                )
            })?;
            (tokenizer, Some(family))
        };

        let mut padding = tokenizer.get_padding().cloned();
        let explicit_pad = token("pad_token");
        let pad = explicit_pad
            .or_else(|| family.and_then(|family| family.default_pad_token))
            .and_then(|name| tokenizer.token_to_id(name).map(|id| (name.to_owned(), id)))
            .or_else(|| {
                let id = u32::try_from(config.get("pad_token_id")?.as_u64()?).ok()?;
                Some((tokenizer.id_to_token(id)?, id))
            });
        if let Some((name, id)) = pad {
            let params = padding.get_or_insert_with(PaddingParams::default);
            params.pad_id = id;
            params.pad_token = name;
        }
        if let Some(params) = &mut padding {
            match settings.get("padding_side").and_then(Value::as_str) {
                Some("left") => params.direction = tokenizers::PaddingDirection::Left,
                Some("right") => params.direction = tokenizers::PaddingDirection::Right,
                _ => {}
            }
        }
        let mut truncation = tokenizer.get_truncation().cloned().unwrap_or_default();
        match settings.get("truncation_side").and_then(Value::as_str) {
            Some("left") => truncation.direction = tokenizers::TruncationDirection::Left,
            Some("right") => truncation.direction = tokenizers::TruncationDirection::Right,
            _ => {}
        }
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(tokenizer_error)?;
        Ok(Self {
            tokenizer,
            padding,
            truncation,
        })
    }

    pub fn from_source(source: &super::ModelSource) -> Result<Self> {
        let snapshot = source.resolve(super::SnapshotAssets::Tokenizer)?;
        Self::from_pretrained(snapshot.directory)
    }

    /// Writes serialized tokenizer assets with padding metadata and truncation direction.
    pub fn save_pretrained(&self, directory: impl AsRef<Path>) -> Result<()> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory)?;
        let mut tokenizer = self.tokenizer.clone();
        tokenizer.with_padding(self.padding.clone());
        let temp = tempfile::NamedTempFile::new_in(directory)?;
        tokenizer
            .save(temp.path(), false)
            .map_err(tokenizer_error)?;
        let settings = serde_json::json!({
            "padding_side": self.padding.as_ref().map(|p| match p.direction {
                tokenizers::PaddingDirection::Left => "left",
                tokenizers::PaddingDirection::Right => "right",
            }),
            "truncation_side": match self.truncation.direction {
                tokenizers::TruncationDirection::Left => "left",
                tokenizers::TruncationDirection::Right => "right",
            },
            "pad_token": self.padding.as_ref().map(|p| &p.pad_token),
        });
        let metadata = tempfile::NamedTempFile::new_in(directory)?;
        fs::write(metadata.path(), serde_json::to_vec_pretty(&settings)?)?;
        temp.persist(directory.join("tokenizer.json"))?;
        metadata.persist(directory.join("tokenizer_config.json"))?;
        Ok(())
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn encode(
        &self,
        text: &str,
        pair: Option<&str>,
        options: TokenizerOptions,
    ) -> Result<tokenizers::Encoding> {
        self.configured(options, pair.is_some())?
            .encode(encode_input(text, pair), options.add_special_tokens)
            .map_err(tokenizer_error)
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(tokenizer_error)
    }

    pub fn encode_batch(
        &self,
        texts: &[(&str, Option<&str>)],
        options: TokenizerOptions,
    ) -> Result<Vec<tokenizers::Encoding>> {
        let inputs: Vec<_> = texts
            .iter()
            .map(|&(text, pair)| encode_input(text, pair))
            .collect();
        self.configured(options, texts.iter().any(|(_, pair)| pair.is_some()))?
            .encode_batch(inputs, options.add_special_tokens)
            .map_err(tokenizer_error)
    }

    /// Converts a rectangular batch to the three model inputs. Use padding
    /// when different samples have different token counts.
    pub fn encode_tensors(
        &self,
        texts: &[(&str, Option<&str>)],
        options: TokenizerOptions,
        device: Device,
    ) -> Result<TokenizerBatch> {
        let encoded = self.encode_batch(texts, options)?;
        let seq = encoded.first().context("empty tokenizer batch")?.len();
        ensure!(
            encoded.iter().all(|item| item.len() == seq),
            "ragged tokenizer batch; enable padding"
        );
        let shape = [i64::try_from(encoded.len())?, i64::try_from(seq)?];
        let tensor = |get: fn(&tokenizers::Encoding) -> &[u32]| -> Result<Tensor> {
            let values: Vec<_> = encoded
                .iter()
                .flat_map(get)
                .map(|&value| i64::from(value))
                .collect();
            Ok(Tensor::f_from_slice(&values)?
                .f_reshape(shape)?
                .f_to_device(device)?)
        };
        Ok(TokenizerBatch {
            input_ids: tensor(tokenizers::Encoding::get_ids)?,
            attention_mask: tensor(tokenizers::Encoding::get_attention_mask)?,
            token_type_ids: tensor(tokenizers::Encoding::get_type_ids)?,
        })
    }

    fn configured(&self, options: TokenizerOptions, has_pair: bool) -> Result<Cow<'_, Tokenizer>> {
        if options.max_length.is_none() && matches!(options.padding, TokenizerPadding::None) {
            return Ok(Cow::Borrowed(&self.tokenizer));
        }
        let mut tokenizer = self.tokenizer.clone();
        if let Some(max_length) = options.max_length {
            ensure!(max_length > 0, "tokenizer max_length must be positive");
            if let Some(processor) = tokenizer.get_post_processor() {
                // The backend also consults single-sequence overhead when
                // setting truncation, even if this call omits special tokens.
                let minimum = if options.add_special_tokens && has_pair {
                    processor
                        .added_tokens(true)
                        .max(processor.added_tokens(false))
                } else {
                    processor.added_tokens(false)
                };
                ensure!(
                    max_length >= minimum,
                    "tokenizer max_length does not fit special tokens"
                );
            }
            let mut truncation = self.truncation.clone();
            truncation.max_length = max_length;
            truncation.stride = 0;
            tokenizer
                .with_truncation(Some(truncation))
                .map_err(tokenizer_error)?;
        }
        let strategy = match options.padding {
            TokenizerPadding::None => return Ok(Cow::Owned(tokenizer)),
            TokenizerPadding::Longest => PaddingStrategy::BatchLongest,
            TokenizerPadding::MaxLength(length) => {
                ensure!(length > 0, "padding length must be positive");
                PaddingStrategy::Fixed(length)
            }
        };
        let mut padding = self
            .padding
            .clone()
            .context("padding requires a configured pad token")?;
        padding.strategy = strategy;
        tokenizer.with_padding(Some(padding));
        Ok(Cow::Owned(tokenizer))
    }
}

fn encode_input<'a>(text: &'a str, pair: Option<&'a str>) -> EncodeInput<'a> {
    match pair {
        Some(pair) => (Cow::Borrowed(text), Cow::Borrowed(pair)).into(),
        None => Cow::Borrowed(text).into(),
    }
}

fn metadata(path: &Path) -> Result<Value> {
    match fs::read(path) {
        Ok(bytes) => {
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Value::Null),
        Err(error) => Err(error).with_context(|| format!("reading {}", path.display())),
    }
}

static LEGACY_FAMILIES: &[TokenizerFamily] =
    &[tokenization_bert::FAMILY, tokenization_gpt2::FAMILY];

fn family_for_metadata(
    class: Option<&str>,
    model_type: Option<&str>,
) -> Option<&'static TokenizerFamily> {
    let class = class.map(|name| name.strip_suffix("Fast").unwrap_or(name));
    LEGACY_FAMILIES
        .iter()
        .find(|family| Some(family.class) == class)
        .or_else(|| {
            LEGACY_FAMILIES
                .iter()
                .find(|family| model_type.is_some_and(|name| family.model_types.contains(&name)))
        })
}

fn resolve_legacy_family(
    directory: &Path,
    class: Option<&str>,
    model_type: Option<&str>,
    mapped: Option<&'static TokenizerFamily>,
) -> Result<&'static TokenizerFamily> {
    let present = |family: &TokenizerFamily| {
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

    if class.is_none_or(str::is_empty) && model_type.is_none_or(str::is_empty) {
        let mut candidates = LEGACY_FAMILIES.iter().filter(|family| present(family));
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
        directory.display(),
    )
}
