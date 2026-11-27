//! Hugging Face SafeTensors checkpoint inspection, copying and export.

use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tch::{Kind, Tensor, nn, no_grad_guard};

use super::AutoConfig;

pub type CheckpointAlias = fn(&str) -> Option<String>;

pub(super) fn no_alias(_: &str) -> Option<String> {
    None
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LoadingPolicy {
    #[default]
    Strict,
    /// Permit missing or differently sized weights in the task head registered
    /// by the selected factory, keeping their initialized values.
    InitializeTaskHead,
}

#[derive(Debug, Default)]
pub struct LoadingInfo {
    pub loaded_keys: Vec<String>,
    pub missing_keys: Vec<String>,
    pub unexpected_keys: Vec<String>,
    pub mismatched_keys: Vec<WeightMismatch>,
    pub aliases: Vec<(String, String)>,
    pub initialized_keys: Vec<String>,
}

/// Strict loading failed during preflight. No model weights were copied.
#[derive(Debug)]
pub struct CheckpointLoadError {
    pub info: LoadingInfo,
    pub errors: Vec<String>,
}

impl std::fmt::Display for CheckpointLoadError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "checkpoint validation failed: {}",
            self.errors.join(", ")
        )
    }
}

impl std::error::Error for CheckpointLoadError {}

#[derive(Debug, PartialEq, Eq)]
pub struct WeightMismatch {
    pub name: String,
    pub checkpoint_shape: Vec<i64>,
    pub model_shape: Vec<i64>,
}

#[derive(Deserialize)]
pub(super) struct ShardIndex {
    pub weight_map: BTreeMap<String, String>,
}

pub(super) fn valid_relative_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

pub(super) fn read_index(path: &Path) -> Result<ShardIndex> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))
}

#[derive(Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<i64>,
    data_offsets: [u64; 2],
}

impl TensorMeta {
    fn kind(&self) -> Result<Kind> {
        dtype_kind(&self.dtype)
            .with_context(|| format!("unsupported SafeTensors dtype {}", self.dtype))
    }
}

pub(super) fn dtype_kind(dtype: &str) -> Option<Kind> {
    Some(match dtype {
        "F64" | "float64" | "torch.float64" | "double" => Kind::Double,
        "F32" | "float32" | "torch.float32" | "float" => Kind::Float,
        "F16" | "float16" | "torch.float16" | "half" => Kind::Half,
        "BF16" | "bfloat16" | "torch.bfloat16" => Kind::BFloat16,
        "I64" => Kind::Int64,
        "I32" => Kind::Int,
        "I16" => Kind::Int16,
        "I8" => Kind::Int8,
        "U8" => Kind::Uint8,
        "BOOL" => Kind::Bool,
        _ => return None,
    })
}

const FLOATS: &[Kind] = &[Kind::Double, Kind::Float, Kind::Half, Kind::BFloat16];

struct Shard {
    path: PathBuf,
    start: u64,
    length: u64,
    tensors: BTreeMap<String, TensorMeta>,
}

impl Shard {
    fn open(path: PathBuf) -> Result<Self> {
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let length = file.metadata()?.len();
        let mut raw = [0; 8];
        file.read_exact(&mut raw)?;
        let count = u64::from_le_bytes(raw);
        ensure!(
            count <= 100_000_000 && count <= length.saturating_sub(8),
            "invalid SafeTensors header in {}",
            path.display()
        );
        let mut header = vec![0; usize::try_from(count)?];
        file.read_exact(&mut header)?;
        let mut value: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
            .with_context(|| format!("reading SafeTensors header {}", path.display()))?;
        value.remove("__metadata__");
        let tensors = serde_json::from_value(value.into())?;
        Ok(Self {
            path,
            start: count + 8,
            length,
            tensors,
        })
    }

    fn read(&self, file: &mut File, key: &str) -> Result<Tensor> {
        let meta = self
            .tensors
            .get(key)
            .with_context(|| format!("weight {key} missing from {}", self.path.display()))?;
        let kind = meta.kind()?;
        let [begin, end] = meta.data_offsets;
        ensure!(
            begin <= end && end <= self.length - self.start,
            "invalid offsets for weight {key}"
        );
        let bytes = meta
            .shape
            .iter()
            .try_fold(kind.elt_size_in_bytes(), |count, &n| {
                count.checked_mul(usize::try_from(n).ok()?)
            })
            .with_context(|| format!("invalid shape for weight {key}"))?;
        ensure!(
            u64::try_from(bytes)? == end - begin,
            "invalid byte length for weight {key}"
        );
        file.seek(SeekFrom::Start(self.start + begin))?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)?;
        data.resize(bytes, 0);
        file.read_exact(&mut data)?;
        ensure!(
            kind != Kind::Bool || data.iter().all(|&byte| byte <= 1),
            "invalid boolean weight {key}"
        );
        #[cfg(target_endian = "big")]
        for chunk in data.chunks_exact_mut(kind.elt_size_in_bytes()) {
            chunk.reverse();
        }
        Ok(Tensor::f_from_data_size(&data, &meta.shape, kind)?)
    }
}

pub(super) struct Checkpoint {
    shards: Vec<Shard>,
    locations: BTreeMap<String, usize>,
}

impl Checkpoint {
    pub(super) fn open(directory: &Path) -> Result<Self> {
        let single = directory.join("model.safetensors");
        if single.is_file() {
            let shard = Shard::open(single)?;
            let locations = shard.tensors.keys().map(|key| (key.clone(), 0)).collect();
            return Ok(Self {
                shards: vec![shard],
                locations,
            });
        }
        let index_path = directory.join("model.safetensors.index.json");
        let weights = read_index(&index_path)
            .with_context(|| format!("expected {} or {}", single.display(), index_path.display()))?
            .weight_map;
        let mut shards = Vec::new();
        let mut indices = BTreeMap::new();
        let mut locations = BTreeMap::new();
        for (name, filename) in weights {
            let file = Path::new(&filename);
            ensure!(
                file.extension().is_some_and(|ext| ext == "safetensors")
                    && valid_relative_path(file),
                "invalid checkpoint shard filename {}",
                file.display()
            );
            let index = if let Some(&index) = indices.get(&filename) {
                index
            } else {
                let index = shards.len();
                shards.push(Shard::open(directory.join(file))?);
                indices.insert(filename, index);
                index
            };
            locations.insert(name, index);
        }
        Ok(Self { shards, locations })
    }

    pub(super) fn float_kind(&self) -> Option<Kind> {
        self.locations.iter().find_map(|(key, &idx)| {
            let kind = self.shards[idx].tensors.get(key)?.kind().ok()?;
            FLOATS.contains(&kind).then_some(kind)
        })
    }

    pub(super) fn load(
        &self,
        vars: &nn::VarStore,
        alias: CheckpointAlias,
        policy: LoadingPolicy,
        head_prefixes: &[&str],
    ) -> Result<LoadingInfo> {
        let mut info = LoadingInfo::default();
        let mut params: Vec<_> = vars.variables().into_iter().collect();
        params.sort_by(|a, b| a.0.cmp(&b.0));
        let mut used = HashSet::new();
        let mut copies = Vec::new();
        let mut errors = Vec::new();
        let allow = |name: &str| {
            policy == LoadingPolicy::InitializeTaskHead
                && head_prefixes.iter().any(|prefix| name.starts_with(prefix))
        };
        for (name, target) in params {
            let mut source = name.clone();
            if !self.locations.contains_key(&source)
                && let Some(alternate) = alias(&name)
                && self.locations.contains_key(&alternate)
            {
                info.aliases.push((name.clone(), alternate.clone()));
                source = alternate;
            }
            let Some(&idx) = self.locations.get(&source) else {
                if allow(&name) {
                    info.initialized_keys.push(name.clone());
                } else {
                    errors.push(format!("missing weight {name}"));
                }
                info.missing_keys.push(name);
                continue;
            };
            let meta = self.shards[idx].tensors.get(&source).with_context(|| {
                format!(
                    "weight {source} missing from {}",
                    self.shards[idx].path.display()
                )
            })?;
            used.insert(source.clone());
            if meta.shape != target.size() {
                if allow(&name) {
                    info.initialized_keys.push(name.clone());
                } else {
                    errors.push(format!(
                        "{name}: checkpoint shape {:?}, model shape {:?}",
                        meta.shape,
                        target.size()
                    ));
                }
                info.mismatched_keys.push(WeightMismatch {
                    name,
                    checkpoint_shape: meta.shape.clone(),
                    model_shape: target.size(),
                });
                continue;
            }
            let source_kind = meta.kind()?;
            let target_kind = target.f_kind()?;
            ensure!(
                source_kind == target_kind
                    || (FLOATS.contains(&source_kind) && FLOATS.contains(&target_kind)),
                "{name}: checkpoint dtype {source_kind:?} is incompatible with model dtype {target_kind:?}"
            );
            copies.push((idx, source, name, target));
        }
        info.unexpected_keys = self
            .locations
            .keys()
            .filter(|key| !used.contains(*key))
            .cloned()
            .collect();
        if !errors.is_empty() {
            return Err(CheckpointLoadError { info, errors }.into());
        }
        copies.sort_by_key(|item| item.0);
        let _guard = no_grad_guard();
        let mut active = None;
        for (idx, source, name, mut target) in copies {
            if active.as_ref().is_none_or(|(index, _)| *index != idx) {
                let path = &self.shards[idx].path;
                active = Some((
                    idx,
                    File::open(path).with_context(|| format!("opening {}", path.display()))?,
                ));
            }
            let (_, file) = active.as_mut().expect("active checkpoint shard");
            let value = self.shards[idx].read(file, &source)?;
            target
                .f_copy_(&value)
                .with_context(|| format!("copying weight {name}"))?;
            info.loaded_keys.push(name);
        }
        info.loaded_keys.sort();
        Ok(info)
    }
}

pub fn load_safetensors(
    directory: impl AsRef<Path>,
    vars: &nn::VarStore,
    alias: CheckpointAlias,
) -> Result<()> {
    Checkpoint::open(directory.as_ref())?.load(vars, alias, LoadingPolicy::Strict, &[])?;
    Ok(())
}

/// Saves configuration and model weights to a local HF-compatible directory.
pub fn save_pretrained(
    directory: impl AsRef<Path>,
    config: &AutoConfig,
    vars: &nn::VarStore,
) -> Result<()> {
    let directory = directory.as_ref();
    fs::create_dir_all(directory)?;
    let mut raw = config.as_json().clone();
    let mut weights: Vec<_> = vars.variables().into_iter().collect();
    weights.sort_by(|a, b| a.0.cmp(&b.0));
    if let Some(kind) = weights
        .iter()
        .map(|(_, tensor)| tensor.kind())
        .find(|kind| FLOATS.contains(kind))
    {
        raw["dtype"] = match kind {
            Kind::Double => "float64",
            Kind::Half => "float16",
            Kind::BFloat16 => "bfloat16",
            _ => "float32",
        }
        .into();
    }
    let config = serde_json::to_vec_pretty(&raw)?;
    let temp = tempfile::NamedTempFile::new_in(directory)?;
    Tensor::write_safetensors(&weights, temp.path())?;
    let temp_config = tempfile::NamedTempFile::new_in(directory)?;
    fs::write(temp_config.path(), config)?;
    temp.persist(directory.join("model.safetensors"))?;
    temp_config.persist(directory.join("config.json"))?;
    Ok(())
}

/// Saves a model and its tokenizer in the same local snapshot directory.
pub fn save_pretrained_with_tokenizer(
    directory: impl AsRef<Path>,
    config: &AutoConfig,
    vars: &nn::VarStore,
    tokenizer: &super::AutoTokenizer,
) -> Result<()> {
    let directory = directory.as_ref();
    save_pretrained(directory, config, vars)?;
    tokenizer.save_pretrained(directory)
}
