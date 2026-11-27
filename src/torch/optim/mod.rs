//! Training optimizers with ordered parameter groups and checkpoint support.
//!
//! The per-parameter Adafactor, Adadelta, Adagrad, Adamax, ASGD, NAdam, RAdam,
//! RMSprop, Rprop and SparseAdam implementations use scalar learning rates and
//! eager ATen operations. Configure them with their corresponding config types.
//! Adagrad accepts dense and COO sparse gradients, while SparseAdam uses COO
//! sparse gradients for dense parameters. LBFGS uses one parameter group and
//! reevaluates a loss closure for each objective evaluation.

pub mod adadelta;
pub mod adafactor;
pub mod adagrad;
pub mod adam;
pub mod adamax;
pub mod adamw;
mod adaptive;
pub mod asgd;
pub mod checkpoint;
mod fused;
pub mod lbfgs;
pub mod lr_scheduler;
pub mod muon;
pub mod nadam;
pub mod radam;
pub mod rmsprop;
pub mod rprop;
pub mod sam;
pub mod sgd;
pub mod sparse_adam;

use std::collections::HashSet;

use anyhow::{Result, bail, ensure};
use tch::{Device, Tensor, nn};

/// Updates model parameters and exports or restores optimizer state between steps.
/// Model weights are checkpointed separately.
pub trait Optimizer {
    type State;
    type GroupConfig;

    /// Appends an ordered, nonempty group and returns its zero-based index.
    /// Supply the full configuration for the new group.
    fn add_param_group(&mut self, params: Vec<Tensor>, config: Self::GroupConfig) -> Result<usize>;

    fn zero_grad(&mut self);
    fn trainable_variables(&self) -> Vec<Tensor>;

    /// Sets the learning rate of an existing, zero-indexed parameter group.
    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()>;

    /// With a closure, the optimizer clears gradients and runs backward on the
    /// returned loss. The closure only computes the loss and may run more than
    /// once. Without a closure, use existing gradients if supported.
    /// Returns the detached loss when a closure is supplied.
    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>>;

    fn state_dict(&self) -> Result<Self::State>;
    fn load_state_dict(&mut self, state: &Self::State) -> Result<()>;
}

impl Optimizer for nn::Optimizer {
    type State = ();
    type GroupConfig = ();

    fn add_param_group(&mut self, _params: Vec<Tensor>, _config: ()) -> Result<usize> {
        bail!("tch::nn::Optimizer manages parameters and groups through its VarStore")
    }

    /// The tch setter panics if the group does not exist.
    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        ensure!(
            lr.is_finite() && lr >= 0.0,
            "learning rate must be finite and non-negative"
        );
        nn::Optimizer::set_lr_group(self, group, lr);
        Ok(())
    }

    fn zero_grad(&mut self) {
        nn::Optimizer::zero_grad(self);
    }

    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let loss = if let Some(loss_fn) = loss_fn {
            self.zero_grad();
            let loss = loss_fn()?;
            loss.f_backward()?;
            Some(loss.f_detach()?)
        } else {
            None
        };
        nn::Optimizer::step(self);
        Ok(loss)
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        nn::Optimizer::trainable_variables(self)
    }

    fn state_dict(&self) -> Result<Self::State> {
        bail!("tch::nn::Optimizer does not expose its optimizer state")
    }

    fn load_state_dict(&mut self, _state: &Self::State) -> Result<()> {
        bail!("tch::nn::Optimizer does not support loading optimizer state")
    }
}

fn var_store_groups<C: Copy>(vars: &nn::VarStore, config: C) -> Result<Vec<(Vec<Tensor>, C)>> {
    let mut groups = Vec::new();
    let vars = vars
        .variables_
        .lock()
        .map_err(|_| anyhow::anyhow!("VarStore lock poisoned"))?;
    for var in &vars.trainable_variables {
        if !var.tensor.requires_grad() {
            continue;
        }
        let count = var
            .group
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("invalid optimizer group index"))?;
        if groups.len() < count {
            groups.try_reserve(count - groups.len())?;
            groups.resize_with(count, || (Vec::new(), config));
        }
        groups[var.group].0.push(var.tensor.shallow_clone());
    }
    Ok(groups)
}

fn foreach_enabled(setting: Option<bool>, device: Device) -> bool {
    setting.unwrap_or(matches!(device, Device::Cuda(_)))
}

fn validate_new_params(existing: impl IntoIterator<Item = Tensor>, new: &[Tensor]) -> Result<()> {
    let mut seen = HashSet::new();
    let mut empty = Vec::new();
    for param in existing {
        if param.numel() == 0 {
            empty.push(param);
        } else {
            seen.insert((param.device(), param.data_ptr()));
        }
    }
    for param in new {
        if param.numel() == 0 {
            for previous in &empty {
                ensure!(
                    !param.f_is_set_to(previous)?,
                    "duplicate optimizer parameter"
                );
            }
            empty.push(param.shallow_clone());
        } else {
            ensure!(
                seen.insert((param.device(), param.data_ptr())),
                "duplicate optimizer parameter"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Kind;

    fn weights() -> Result<Tensor> {
        Ok(Tensor::f_ones([2, 2], (Kind::Float, Device::Cpu))?.set_requires_grad(true))
    }

    fn append_group<O: Optimizer>(
        optimizer: &mut O,
        first: &Tensor,
        second: &Tensor,
        config: O::GroupConfig,
    ) -> Result<()>
    where
        O::GroupConfig: Copy,
    {
        assert!(
            optimizer
                .add_param_group(vec![first.shallow_clone()], config)
                .is_err()
        );
        assert!(
            optimizer
                .add_param_group(vec![second.shallow_clone(), second.shallow_clone()], config,)
                .is_err()
        );
        assert_eq!(
            optimizer.add_param_group(vec![second.shallow_clone()], config)?,
            1
        );
        optimizer.set_lr_group(1, 0.042)?;
        assert_eq!(optimizer.trainable_variables().len(), 2);
        Ok(())
    }

    #[test]
    fn append_group_keeps_existing_state_and_uses_new_group_config() -> Result<()> {
        let first = weights()?;
        let second = weights()?;
        let config = sgd::SgdConfig {
            momentum: 0.9,
            ..Default::default()
        };
        let mut sgd = sgd::Sgd::new([first.shallow_clone()], config)?;
        sgd.backward_step(&first.f_sum(Kind::Float)?)?;
        let saved = sgd.state_dict()?;
        append_group(&mut sgd, &first, &second, config)?;
        let state = sgd.state_dict()?;
        let previous = saved.groups[0].momentum_buffers[0].as_ref().unwrap();
        assert!(previous.f_equal(state.groups[0].momentum_buffers[0].as_ref().unwrap())?);
        assert!(state.groups[1].momentum_buffers[0].is_none());
        assert_eq!(state.groups[1].config.lr, 0.042);

        let config = adamw::AdamWConfig::default();
        let mut adamw = adamw::AdamW::new([first.shallow_clone()], config)?;
        append_group(&mut adamw, &first, &second, config)?;
        assert_eq!(adamw.state_dict()?.groups[1].config.lr, 0.042);
        Ok(())
    }

    #[test]
    fn sam_delegates_group_addition_and_muon_restores_appended_groups() -> Result<()> {
        let first = weights()?;
        let second = weights()?;
        let config = muon::MuonConfig::default();
        let mut optimizer = sam::Sam::new(
            muon::Muon::new([first.shallow_clone()], config)?,
            sam::SamConfig::default(),
        )?;
        append_group(&mut optimizer, &first, &second, config)?;
        let _ = optimizer.step(|| Ok(second.f_square()?.f_sum(Kind::Float)?))?;
        let state = optimizer.state_dict()?;
        assert_eq!(state.base_optimizer.config.lr, config.lr);
        let group = &state.base_optimizer.additional_groups[0];
        assert_eq!(group.config.lr, 0.042);
        assert!(group.momentum_buffers[0].is_some());

        let mut restored = muon::Muon::new([weights()?], config)?;
        assert!(restored.load_state_dict(&state.base_optimizer).is_err());
        restored.add_param_group(vec![weights()?], config)?;
        restored.load_state_dict(&state.base_optimizer)?;
        let restored = restored.state_dict()?;
        assert_eq!(restored.additional_groups[0].config.lr, 0.042);
        let previous = group.momentum_buffers[0].as_ref().unwrap();
        assert!(
            previous.f_equal(
                restored.additional_groups[0].momentum_buffers[0]
                    .as_ref()
                    .unwrap()
            )?
        );
        Ok(())
    }
}

#[cfg(test)]
mod pytorch_tests;
