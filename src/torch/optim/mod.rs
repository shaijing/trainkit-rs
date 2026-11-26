pub mod lr_scheduler;
pub mod muon;
pub mod sam;

use anyhow::{Result, bail};
use tch::{Tensor, nn};

/// Updates model parameters and exports or restores optimizer state between steps.
/// Model weights are checkpointed separately.
pub trait Optimizer {
    type State;

    fn zero_grad(&mut self);
    fn trainable_variables(&self) -> Vec<Tensor>;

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
