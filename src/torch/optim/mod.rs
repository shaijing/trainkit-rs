pub mod lr_scheduler;
pub mod muon;
pub mod sam;

use anyhow::Result;
use tch::{Tensor, nn};

/// Exports and restores optimizer state between complete training steps.
/// Model weights are checkpointed separately.
pub trait Optimizer {
    type State;

    fn state_dict(&self) -> Result<Self::State>;
    fn load_state_dict(&mut self, state: &Self::State) -> Result<()>;
}

/// Operations SAM needs from its base optimizer.
pub trait GradientOptimizer {
    fn zero_grad(&mut self);
    fn step(&mut self) -> Result<()>;
    fn trainable_variables(&self) -> Vec<Tensor>;
}

impl GradientOptimizer for nn::Optimizer {
    fn zero_grad(&mut self) {
        nn::Optimizer::zero_grad(self);
    }

    fn step(&mut self) -> Result<()> {
        nn::Optimizer::step(self);
        Ok(())
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        nn::Optimizer::trainable_variables(self)
    }
}
