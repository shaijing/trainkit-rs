pub mod adam;
pub mod adamw;
pub mod lr_scheduler;
pub mod muon;
pub mod sam;
pub mod sgd;

use anyhow::{Result, bail, ensure};
use tch::{Device, Tensor, nn};

/// Updates model parameters and exports or restores optimizer state between steps.
/// Model weights are checkpointed separately.
pub trait Optimizer {
    type State;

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
