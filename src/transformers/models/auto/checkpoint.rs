//! Local Hugging Face SafeTensors snapshots.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Component, Path},
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tch::{Kind, Tensor, nn, no_grad_guard};

/// Maps an expected VarStore key to an alternate checkpoint key.
pub type CheckpointAlias = fn(&str) -> Option<String>;

pub(super) fn no_alias(_: &str) -> Option<String> {
    None
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: HashMap<String, String>,
}

/// Loads single-file or indexed sharded weights into an already built model.
/// Extra checkpoint tensors are allowed, as when loading a task checkpoint
/// into a backbone. A direct name always takes precedence over an alias.
pub fn load_safetensors(
    directory: impl AsRef<Path>,
    vars: &nn::VarStore,
    alias: CheckpointAlias,
) -> Result<()> {
    let directory = directory.as_ref();
    let weights = directory.join("model.safetensors");
    let mut params: Vec<_> = vars.variables().into_iter().collect();
    params.sort_by(|a, b| a.0.cmp(&b.0));
    if weights.is_file() {
        let tensors = read_weights(&weights)?;
        let _guard = no_grad_guard();
        for (name, mut target) in params {
            let source = tensors
                .get(&name)
                .or_else(|| alias(&name).and_then(|key| tensors.get(&key)))
                .with_context(|| format!("missing weight {name} in {}", weights.display()))?;
            copy_weight(&name, &mut target, source)?;
        }
        return Ok(());
    }

    let index_path = directory.join("model.safetensors.index.json");
    let bytes = fs::read(&index_path).with_context(|| {
        format!(
            "reading {} (or provide {})",
            index_path.display(),
            weights.display()
        )
    })?;
    let index: ShardIndex = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing {}", index_path.display()))?;
    let mut shards = BTreeMap::<_, Vec<_>>::new();
    for (name, target) in params {
        let source = if index.weight_map.contains_key(&name) {
            name.clone()
        } else {
            alias(&name)
                .filter(|key| index.weight_map.contains_key(key))
                .with_context(|| format!("missing weight {name} in {}", index_path.display()))?
        };
        let file = Path::new(&index.weight_map[&source]);
        ensure!(
            file.extension().is_some_and(|ext| ext == "safetensors")
                && file
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
            "invalid checkpoint shard filename {}",
            file.display()
        );
        shards.entry(file).or_default().push((name, source, target));
    }
    let _guard = no_grad_guard();
    for (file, entries) in shards {
        let path = directory.join(file);
        let tensors = read_weights(&path)?;
        for (name, source, mut target) in entries {
            let value = tensors
                .get(&source)
                .with_context(|| format!("weight {source} missing from {}", path.display()))?;
            copy_weight(&name, &mut target, value)?;
        }
    }
    Ok(())
}

fn read_weights(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(Tensor::read_safetensors(path)
        .with_context(|| format!("loading weights from {}", path.display()))?
        .into_iter()
        .collect())
}

fn copy_weight(name: &str, target: &mut Tensor, value: &Tensor) -> Result<()> {
    ensure!(
        value.size() == target.size(),
        "{name}: checkpoint shape {:?}, model shape {:?}",
        value.size(),
        target.size()
    );
    let source_kind = value.f_kind()?;
    let target_kind = target.f_kind()?;
    let floats = [Kind::Float, Kind::Half, Kind::BFloat16, Kind::Double];
    ensure!(
        source_kind == target_kind
            || (floats.contains(&source_kind) && floats.contains(&target_kind)),
        "{name}: checkpoint dtype {source_kind:?} is incompatible with model dtype {target_kind:?}"
    );
    target
        .f_copy_(value)
        .with_context(|| format!("copying weight {name}"))?;
    Ok(())
}
