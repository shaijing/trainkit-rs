//! Shared local and Hugging Face Hub snapshot resolution.

use std::{
    env, fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use reqwest::{StatusCode, Url, blocking::Client};
use serde::Deserialize;

use super::checkpoint::{read_index, valid_relative_path};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotAssets {
    Config,
    Tokenizer,
    Model,
    All,
}

#[derive(Debug, Clone)]
pub enum ModelSource {
    Local(PathBuf),
    Hub(HubSnapshot),
}

#[derive(Debug, Clone)]
pub struct HubSnapshot {
    pub repo_id: String,
    pub revision: String,
    pub subfolder: PathBuf,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
}

impl HubSnapshot {
    pub fn new(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            revision: "main".into(),
            subfolder: PathBuf::new(),
            cache_dir: None,
            offline: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedSnapshot {
    pub directory: PathBuf,
    pub commit: Option<String>,
}

impl ModelSource {
    pub fn resolve(&self, assets: SnapshotAssets) -> Result<ResolvedSnapshot> {
        match self {
            Self::Local(directory) => {
                ensure!(
                    directory.is_dir(),
                    "not a snapshot directory: {}",
                    directory.display()
                );
                check_assets(directory, assets)?;
                Ok(ResolvedSnapshot {
                    directory: directory.clone(),
                    commit: None,
                })
            }
            Self::Hub(hub) => hub.resolve(assets),
        }
    }
}

fn tokenizer_assets(directory: &Path) -> bool {
    directory.join("tokenizer.json").is_file()
        || directory.join("vocab.txt").is_file()
        || (directory.join("vocab.json").is_file() && directory.join("merges.txt").is_file())
}

fn shard_files(directory: &Path) -> Result<Vec<String>> {
    let mut files: Vec<_> = read_index(&directory.join("model.safetensors.index.json"))?
        .weight_map
        .into_values()
        .collect();
    files.sort();
    files.dedup();
    for file in &files {
        let path = Path::new(file);
        ensure!(
            valid_relative_path(path) && path.extension().is_some_and(|ext| ext == "safetensors"),
            "invalid checkpoint shard filename {file:?}"
        );
    }
    Ok(files)
}

fn check_assets(directory: &Path, assets: SnapshotAssets) -> Result<()> {
    if assets != SnapshotAssets::Tokenizer {
        ensure!(
            directory.join("config.json").is_file(),
            "missing config.json in {}",
            directory.display()
        );
    }
    if matches!(assets, SnapshotAssets::Tokenizer | SnapshotAssets::All) {
        ensure!(
            tokenizer_assets(directory),
            "missing tokenizer assets in {}",
            directory.display()
        );
    }
    if matches!(assets, SnapshotAssets::Model | SnapshotAssets::All)
        && !directory.join("model.safetensors").is_file()
    {
        let shards = shard_files(directory)?;
        ensure!(
            !shards.is_empty() && shards.iter().all(|name| directory.join(name).is_file()),
            "incomplete SafeTensors checkpoint in {}",
            directory.display()
        );
    }
    Ok(())
}

fn cache_root() -> Result<PathBuf> {
    if let Some(path) = env::var_os("HF_HUB_CACHE") {
        return Ok(path.into());
    }
    if let Some(path) = env::var_os("HF_HOME") {
        return Ok(PathBuf::from(path).join("hub"));
    }
    if let Some(path) = env::var_os("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(path).join("huggingface/hub"));
    }
    Ok(
        PathBuf::from(env::var_os("HOME").context("set HF_HUB_CACHE or HOME")?)
            .join(".cache/huggingface/hub"),
    )
}

fn commit_hash(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl HubSnapshot {
    fn resolve(&self, assets: SnapshotAssets) -> Result<ResolvedSnapshot> {
        let parts: Vec<_> = self.repo_id.split('/').collect();
        ensure!(
            (1..=2).contains(&parts.len())
                && parts.iter().all(|part| {
                    !part.is_empty()
                        && !part.starts_with('.')
                        && part
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
                }),
            "invalid Hugging Face model repo_id"
        );
        ensure!(
            !self.revision.contains('\\') && valid_relative_path(Path::new(&self.revision)),
            "invalid Hugging Face revision"
        );
        ensure!(
            self.subfolder.as_os_str().is_empty() || valid_relative_path(&self.subfolder),
            "invalid snapshot subfolder"
        );
        let root = self.cache_dir.clone().map_or_else(cache_root, Ok)?;
        let repo = root.join(format!("models--{}", parts.join("--")));
        let reference = repo.join("refs").join(&self.revision);
        let lookup = if commit_hash(&self.revision) {
            Some(self.revision.clone())
        } else {
            match fs::read_to_string(&reference) {
                Ok(commit) => Some(commit.trim().to_owned()),
                Err(error) if error.kind() == io::ErrorKind::NotFound => None,
                Err(error) => {
                    return Err(error).with_context(|| format!("reading {}", reference.display()));
                }
            }
        };
        let directory = |commit: &str| repo.join("snapshots").join(commit).join(&self.subfolder);
        if let Some(commit) = &lookup {
            ensure!(
                commit_hash(commit),
                "invalid commit in Hugging Face cache reference"
            );
            let path = directory(commit);
            if check_assets(&path, assets).is_ok() {
                return Ok(ResolvedSnapshot {
                    directory: path,
                    commit: Some(commit.clone()),
                });
            }
        }
        let offline = self.offline
            || env::var("HF_HUB_OFFLINE").is_ok_and(|v| {
                matches!(v.to_ascii_lowercase().as_str(), "1" | "on" | "yes" | "true")
            });
        ensure!(
            !offline,
            "no complete offline Hugging Face snapshot for {} at {}",
            self.repo_id,
            self.revision
        );
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(600))
            .build()?;
        let commit = if commit_hash(&self.revision) {
            self.revision.clone()
        } else {
            #[derive(Deserialize)]
            struct Revision {
                sha: String,
            }
            let url = hub_url(
                ["api", "models"]
                    .into_iter()
                    .chain(parts.iter().copied())
                    .chain(["revision", self.revision.as_str()]),
            )?;
            let response = request(&client, url)?
                .error_for_status()?
                .json::<Revision>()?;
            ensure!(
                commit_hash(&response.sha),
                "Hub returned an invalid commit hash"
            );
            response.sha
        };
        let destination = directory(&commit);
        fs::create_dir_all(&destination)?;
        let download = |name: &str, required: bool| -> Result<bool> {
            let name_path = Path::new(name);
            ensure!(
                valid_relative_path(name_path) && !name.contains('\\'),
                "invalid Hub asset filename"
            );
            let target = destination.join(name_path);
            if target.is_file() {
                return Ok(true);
            }
            let subfolder = path_parts(&self.subfolder)?;
            let file = path_parts(name_path)?;
            let url = hub_url(
                parts
                    .iter()
                    .copied()
                    .chain(["resolve", commit.as_str()])
                    .chain(subfolder)
                    .chain(file),
            )?;
            let mut response = request(&client, url)?;
            if response.status() == StatusCode::NOT_FOUND && !required {
                return Ok(false);
            }
            response = response
                .error_for_status()
                .with_context(|| format!("downloading {name}"))?;
            atomic_write(&target, |output| {
                io::copy(&mut response, output)?;
                Ok(())
            })?;
            Ok(true)
        };
        download("config.json", assets != SnapshotAssets::Tokenizer)?;
        if matches!(assets, SnapshotAssets::Tokenizer | SnapshotAssets::All) {
            download("tokenizer_config.json", false)?;
            download("special_tokens_map.json", false)?;
            if !download("tokenizer.json", false)? && !download("vocab.txt", false)? {
                download("vocab.json", true)?;
                download("merges.txt", true)?;
            }
        }
        if matches!(assets, SnapshotAssets::Model | SnapshotAssets::All)
            && !download("model.safetensors", false)?
        {
            ensure!(
                download("model.safetensors.index.json", false)?,
                "Hub snapshot has no SafeTensors checkpoint; convert legacy weights locally"
            );
            for file in shard_files(&destination)? {
                download(&file, true)?;
            }
        }
        check_assets(&destination, assets)?;
        if !commit_hash(&self.revision) {
            atomic_write(&reference, |output| {
                use std::io::Write;
                output.write_all(commit.as_bytes())?;
                Ok(())
            })?;
        }
        Ok(ResolvedSnapshot {
            directory: destination,
            commit: Some(commit),
        })
    }
}

fn path_parts(path: &Path) -> Result<Vec<&str>> {
    path.iter()
        .map(|part| part.to_str().context("Hub asset path must be UTF-8"))
        .collect()
}

fn hub_url<'a>(segments: impl IntoIterator<Item = &'a str>) -> Result<Url> {
    let mut url = Url::parse("https://huggingface.co")?;
    url.path_segments_mut()
        .map_err(|_| anyhow::anyhow!("invalid Hub base URL"))?
        .extend(segments);
    Ok(url)
}

fn request(client: &Client, url: Url) -> Result<reqwest::blocking::Response> {
    let mut request = client.get(url);
    if let Ok(token) = env::var("HF_TOKEN") {
        request = request.bearer_auth(token);
    }
    Ok(request.send()?)
}

fn atomic_write(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    let parent = path.parent().context("missing file parent")?;
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    write(temp.as_file_mut())?;
    temp.persist(path)?;
    Ok(())
}
