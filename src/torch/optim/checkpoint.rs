//! Saves optimizer and learning rate scheduler state in one Safetensors file.
//!
//! Recreate the model and optimizer with the original parameter group ordering,
//! load model weights separately, then use the two state dictionaries returned
//! by [read_checkpoint]. Apply the restored scheduler to synchronize the LR.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tch::{Device, Tensor};

use super::{Optimizer, lr_scheduler::SchedulerState};

const METADATA_KEY: &str = "trainkit.training_state";
const EMPTY_MARKER: &str = "trainkit.empty_optimizer";
const VERSION: u32 = 1;

/// Converts an optimizer state to serializable metadata and named tensor data.
/// Implementations append tensors in the same order in which they read them.
pub trait CheckpointState: Sized {
    type Metadata: Serialize + DeserializeOwned;

    fn kind() -> String;
    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata;
    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self>;
}

pub(super) fn next_tensor(tensors: &mut VecDeque<Tensor>) -> Result<Tensor> {
    tensors.pop_front().context("missing optimizer tensor")
}

/// Shared metadata for optimizer groups with optional momentum buffers.
#[derive(Serialize, Deserialize)]
pub struct MomentumMetadata<C> {
    config: C,
    has_buffer: Vec<bool>,
}

impl<C> MomentumMetadata<C> {
    pub(super) fn encode(
        config: C,
        buffers: Vec<Option<Tensor>>,
        tensors: &mut Vec<Tensor>,
    ) -> Self {
        let has_buffer = buffers
            .into_iter()
            .map(|buffer| {
                if let Some(buffer) = buffer {
                    tensors.push(buffer);
                    true
                } else {
                    false
                }
            })
            .collect();
        Self { config, has_buffer }
    }

    pub(super) fn decode(self, tensors: &mut VecDeque<Tensor>) -> Result<(C, Vec<Option<Tensor>>)> {
        let buffers = self
            .has_buffer
            .into_iter()
            .map(|has| has.then(|| next_tensor(tensors)).transpose())
            .collect::<Result<_>>()?;
        Ok((self.config, buffers))
    }
}

#[derive(Serialize, Deserialize)]
struct Metadata<O, S> {
    version: u32,
    optimizer_kind: String,
    optimizer: O,
    scheduler: S,
}

/// Writes a checkpoint to a temporary file and replaces the destination on success.
pub fn save_checkpoint<O, S>(path: impl AsRef<Path>, optimizer: &O, scheduler: &S) -> Result<()>
where
    O: Optimizer,
    O::State: CheckpointState,
    S: SchedulerState,
    S::State: Serialize,
{
    let mut tensors = Vec::new();
    let metadata = Metadata {
        version: VERSION,
        optimizer_kind: O::State::kind(),
        optimizer: optimizer.state_dict()?.into_parts(&mut tensors),
        scheduler: scheduler.state_dict()?,
    };
    let metadata = Some(HashMap::from([(
        METADATA_KEY.to_owned(),
        serde_json::to_string(&metadata)?,
    )]));
    let bytes = tensors
        .iter()
        .map(tensor_bytes)
        .collect::<Result<Vec<_>>>()?;
    let mut views = tensors
        .iter()
        .zip(&bytes)
        .enumerate()
        .map(|(index, (tensor, data))| {
            let shape = tensor
                .size()
                .into_iter()
                .map(usize::try_from)
                .collect::<std::result::Result<_, _>>()?;
            let view = TensorView::new(tensor.kind().try_into()?, shape, data)?;
            Ok((tensor_name(index), view))
        })
        .collect::<Result<Vec<_>>>()?;
    // Safetensors 0.3.3 cannot read a metadata-only header. A zero-length
    // marker keeps checkpoints with uninitialized optimizer state readable.
    if views.is_empty() {
        views.push((
            EMPTY_MARKER.to_owned(),
            TensorView::new(Dtype::U8, vec![0], &[])?,
        ));
    }

    let path = path.as_ref();
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(parent)?;
    serialize_to_file(views, &metadata, temp.path())?;
    temp.persist(path)
        .with_context(|| format!("replacing checkpoint {}", path.display()))?;
    Ok(())
}

/// Reads typed state dictionaries without mutating the optimizer or scheduler.
/// Tensor state is read on CPU and moved by the optimizer's `load_state_dict`.
pub fn read_checkpoint<O, S>(path: impl AsRef<Path>) -> Result<(O::State, S::State)>
where
    O: Optimizer,
    O::State: CheckpointState,
    S: SchedulerState,
    S::State: DeserializeOwned,
{
    let path = path.as_ref();
    let bytes = fs::read(path).with_context(|| format!("reading checkpoint {}", path.display()))?;
    let (_, header) = SafeTensors::read_metadata(&bytes)?;
    let payload = header
        .metadata()
        .as_ref()
        .and_then(|metadata| metadata.get(METADATA_KEY))
        .context("missing training state metadata")?;
    // Check the format and optimizer before decoding the typed body.
    let metadata: Metadata<serde_json::Value, serde_json::Value> = serde_json::from_str(payload)?;
    ensure!(
        metadata.version == VERSION,
        "unsupported checkpoint version {}",
        metadata.version
    );
    ensure!(
        metadata.optimizer_kind == O::State::kind(),
        "checkpoint optimizer is {}, expected {}",
        metadata.optimizer_kind,
        O::State::kind()
    );
    let optimizer = serde_json::from_value(metadata.optimizer)?;
    let scheduler = serde_json::from_value(metadata.scheduler)?;
    let file = SafeTensors::deserialize(&bytes)?;
    let mut count = file.len();
    if let Ok(marker) = file.tensor(EMPTY_MARKER) {
        ensure!(
            count == 1 && marker.dtype() == Dtype::U8 && marker.shape() == [0],
            "invalid empty optimizer marker"
        );
        count = 0;
    }
    let mut tensors = (0..count)
        .map(|index| {
            let view = file.tensor(&tensor_name(index))?;
            ensure!(
                view.shape().iter().all(|&dim| i64::try_from(dim).is_ok()),
                "tensor dimension out of range"
            );
            Ok(Tensor::try_from(view)?)
        })
        .collect::<Result<VecDeque<_>>>()?;
    let optimizer = O::State::from_parts(optimizer, &mut tensors)?;
    ensure!(
        tensors.is_empty(),
        "unexpected tensors in optimizer checkpoint"
    );
    Ok((optimizer, scheduler))
}

fn tensor_name(index: usize) -> String {
    format!("optimizer.{index}")
}

fn tensor_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    let tensor = tensor.f_to_device(Device::Cpu)?.f_contiguous()?;
    let mut bytes = vec![0; tensor.numel() * tensor.kind().elt_size_in_bytes()];
    tensor.f_copy_data_u8(&mut bytes, tensor.numel())?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torch::optim::{
        adam::{Adam, AdamW, AdamWConfig},
        lr_scheduler::{LrScheduler, PlateauConfig, ReduceLrOnPlateau, Schedule},
        muon::{Muon, MuonConfig},
        sam::{Sam, SamConfig},
        sgd::{Sgd, SgdConfig},
    };
    use tch::Kind;

    fn weights() -> Result<Tensor> {
        Ok(Tensor::f_ones([2, 3], (Kind::Float, Device::Cpu))?.set_requires_grad(true))
    }

    fn clone_weights(weights: &Tensor) -> Result<Tensor> {
        Ok(weights.f_detach()?.f_detach_copy()?.set_requires_grad(true))
    }

    fn loss(weights: &Tensor) -> Result<Tensor> {
        Ok(weights.f_square()?.f_sum(Kind::Float)?)
    }

    #[test]
    fn sgd_and_cosine_resume_after_safetensors_round_trip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("checkpoint.safetensors");
        let param = weights()?;
        let config = SgdConfig {
            lr: 0.1,
            momentum: 0.9,
            ..Default::default()
        };
        let mut optimizer = Sgd::new([param.shallow_clone(), weights()?], config)?;
        let schedule = Schedule::CosineAnnealing {
            steps: 10,
            min_lr: 0.01,
        };
        let mut scheduler = LrScheduler::new(schedule.clone(), [config.lr])?;

        optimizer.backward_step(&loss(&param)?)?;
        scheduler.step();
        scheduler.apply(&mut optimizer)?;
        save_checkpoint(&path, &optimizer, &scheduler)?;

        let file = fs::read(&path)?;
        let (_, header) = SafeTensors::read_metadata(&file)?;
        assert!(
            header
                .metadata()
                .as_ref()
                .unwrap()
                .contains_key(METADATA_KEY)
        );
        let stored = Tensor::read_safetensors(&path)?;
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].0, "optimizer.0");

        let restored_param = clone_weights(&param)?;
        let mut restored_optimizer = Sgd::new(
            [restored_param.shallow_clone(), weights()?],
            SgdConfig::default(),
        )?;
        let mut restored_scheduler = LrScheduler::new(schedule, [0.9])?;
        let (optimizer_state, scheduler_state) = read_checkpoint::<Sgd, LrScheduler>(&path)?;
        assert!(optimizer_state.groups[0].momentum_buffers[1].is_none());
        restored_optimizer.load_state_dict(&optimizer_state)?;
        restored_scheduler.load_state_dict(&scheduler_state)?;
        assert_eq!(restored_scheduler.step_index(), 1);
        assert_eq!(restored_scheduler.last_lrs(), scheduler.last_lrs());

        for (optimizer, scheduler, weights) in [
            (&mut optimizer, &mut scheduler, &param),
            (
                &mut restored_optimizer,
                &mut restored_scheduler,
                &restored_param,
            ),
        ] {
            scheduler.apply(optimizer)?;
            optimizer.backward_step(&loss(weights)?)?;
        }
        assert!(param.f_equal(&restored_param)?);
        assert_eq!(scheduler.step(), restored_scheduler.step());
        Ok(())
    }

    #[test]
    fn adamw_and_plateau_preserve_moments_and_history() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("checkpoint.safetensors");
        let param = weights()?;
        let config = AdamWConfig {
            amsgrad: true,
            ..Default::default()
        };
        let mut optimizer = AdamW::new([param.shallow_clone()], config)?;
        optimizer.backward_step(&loss(&param)?)?;
        let config = PlateauConfig {
            patience: 0,
            cooldown: 2,
            ..Default::default()
        };
        let mut scheduler = ReduceLrOnPlateau::new(config, [0.001], [0.0])?;
        scheduler.step(1.0);
        scheduler.step(2.0);
        scheduler.apply(&mut optimizer)?;
        save_checkpoint(&path, &optimizer, &scheduler)?;
        assert!(read_checkpoint::<Adam, ReduceLrOnPlateau>(&path).is_err());

        let (optimizer_state, scheduler_state) =
            read_checkpoint::<AdamW, ReduceLrOnPlateau>(&path)?;
        let moment = optimizer_state.groups[0].params[0].as_ref().unwrap();
        assert_eq!(moment.step, 1);
        assert!(moment.max_exp_avg_sq.is_some());
        assert_eq!(scheduler_state.best, Some(1.0));
        assert_eq!(scheduler_state.cooldown_remaining, 2);
        let restored_param = clone_weights(&param)?;
        let mut restored_optimizer =
            AdamW::new([restored_param.shallow_clone()], AdamWConfig::default())?;
        restored_optimizer.load_state_dict(&optimizer_state)?;
        let mut restored_scheduler =
            ReduceLrOnPlateau::new(PlateauConfig::default(), [0.001], [0.0])?;
        restored_scheduler.load_state_dict(&scheduler_state)?;
        for metric in [2.0, 2.0, 2.0] {
            assert_eq!(scheduler.step(metric), restored_scheduler.step(metric));
        }
        optimizer.backward_step(&loss(&param)?)?;
        restored_optimizer.backward_step(&loss(&restored_param)?)?;
        assert!(param.f_equal(&restored_param)?);
        Ok(())
    }

    #[test]
    fn sam_with_muon_exports_appended_groups_and_supports_metadata_only_files() -> Result<()> {
        type SamMuon = Sam<Muon>;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("checkpoint.safetensors");
        let param = weights()?;
        let second = weights()?;
        let config = MuonConfig::default();
        let mut optimizer = Sam::new(Muon::new([param], config)?, SamConfig::default())?;
        optimizer.add_param_group(vec![second.shallow_clone()], config)?;
        optimizer.set_lr_group(1, 0.00042)?;
        let scheduler =
            LrScheduler::new(Schedule::Exponential { gamma: 0.9 }, [config.lr, 0.00042])?;
        save_checkpoint(&path, &optimizer, &scheduler)?;
        let stored = Tensor::read_safetensors(&path)?;
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].0, EMPTY_MARKER);
        assert_eq!(stored[0].1.numel(), 0);
        let (state, _) = read_checkpoint::<SamMuon, LrScheduler>(&path)?;
        assert!(state.base_optimizer.additional_groups[0].momentum_buffers[0].is_none());

        let _ = optimizer.step(|| loss(&second))?;
        save_checkpoint(&path, &optimizer, &scheduler)?;
        let (state, _) = read_checkpoint::<SamMuon, LrScheduler>(&path)?;
        assert_eq!(state.base_optimizer.additional_groups[0].config.lr, 0.00042);
        let buffer = state.base_optimizer.additional_groups[0].momentum_buffers[0]
            .as_ref()
            .unwrap();
        let expected = optimizer.state_dict()?;
        let expected = expected.base_optimizer.additional_groups[0].momentum_buffers[0]
            .as_ref()
            .unwrap();
        assert!(buffer.f_equal(expected)?);
        Ok(())
    }
}
