use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use rivet_vision::datasets::LanceImageDataset;
use rivet_vision::source::ImageSource;

pub fn cached_data_dir() -> Result<PathBuf> {
    let root = PathBuf::from(std::env::var_os("HOME").context("set HOME or pass --data-dir")?)
        .join(".cache/rivet/datasets/derived/lance/cifar10");
    let mut candidates = Vec::new();
    for entry in root.read_dir().with_context(|| {
        format!(
            "reading {}; pass --data-dir to select a CIFAR-10 Lance dataset",
            root.display()
        )
    })? {
        let path = entry?.path();
        if path.join("train.lance").is_dir() && path.join("test.lance").is_dir() {
            candidates.push(path);
        }
    }
    ensure!(
        candidates.len() == 1,
        "expected one CIFAR-10 Lance dataset in {}; pass --data-dir",
        root.display()
    );
    Ok(candidates.remove(0))
}

pub fn open_split(root: &Path, split: &str) -> Result<ImageSource> {
    let path = root.join(format!("{split}.lance"));
    let dataset = LanceImageDataset::open(&path, "image", "label")
        .map_err(|err| anyhow::anyhow!("opening {}: {err}", path.display()))?;
    let source = ImageSource::from_encoded(Arc::new(dataset));
    ensure!(
        !source.is_empty(),
        "empty dataset split: {}",
        path.display()
    );
    Ok(source)
}
