//! Reusable loss configurations with explicit targets and reductions.

use anyhow::Result;
use tch::{Reduction, Tensor};

macro_rules! pointwise_loss {
    ($($name:ident => $method:ident),+ $(,)?) => { $(
        #[derive(Debug, Clone, Copy)]
        pub struct $name { pub reduction: Reduction }

        impl Default for $name {
            fn default() -> Self { Self { reduction: Reduction::Mean } }
        }

        impl $name {
            pub fn f_forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
                Ok(input.$method(target, self.reduction)?)
            }
        }
    )+ };
}

pointwise_loss! { L1Loss => f_l1_loss, MseLoss => f_mse_loss }

#[derive(Debug)]
pub struct CrossEntropyLoss {
    pub weight: Option<Tensor>,
    pub ignore_index: i64,
    pub reduction: Reduction,
    pub label_smoothing: f64,
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: -100,
            reduction: Reduction::Mean,
            label_smoothing: 0.0,
        }
    }
}

impl CrossEntropyLoss {
    pub fn f_forward(&self, logits: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(logits.f_cross_entropy_loss(
            target,
            self.weight.as_ref(),
            self.reduction,
            self.ignore_index,
            self.label_smoothing,
        )?)
    }
}

#[derive(Debug)]
pub struct NllLoss {
    pub weight: Option<Tensor>,
    pub ignore_index: i64,
    pub reduction: Reduction,
}

impl Default for NllLoss {
    fn default() -> Self {
        Self {
            weight: None,
            ignore_index: -100,
            reduction: Reduction::Mean,
        }
    }
}

impl NllLoss {
    pub fn f_forward(&self, log_probs: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(log_probs.f_nll_loss_nd(
            target,
            self.weight.as_ref(),
            self.reduction,
            self.ignore_index,
        )?)
    }
}

#[derive(Debug)]
pub struct BceLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}
impl Default for BceLoss {
    fn default() -> Self {
        Self {
            weight: None,
            reduction: Reduction::Mean,
        }
    }
}
impl BceLoss {
    pub fn f_forward(&self, probabilities: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(probabilities.f_binary_cross_entropy(target, self.weight.as_ref(), self.reduction)?)
    }
}

#[derive(Debug)]
pub struct BceWithLogitsLoss {
    pub weight: Option<Tensor>,
    pub pos_weight: Option<Tensor>,
    pub reduction: Reduction,
}
impl Default for BceWithLogitsLoss {
    fn default() -> Self {
        Self {
            weight: None,
            pos_weight: None,
            reduction: Reduction::Mean,
        }
    }
}
impl BceWithLogitsLoss {
    pub fn f_forward(&self, logits: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(logits.f_binary_cross_entropy_with_logits(
            target,
            self.weight.as_ref(),
            self.pos_weight.as_ref(),
            self.reduction,
        )?)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SmoothL1Loss {
    pub reduction: Reduction,
    pub beta: f64,
}
impl Default for SmoothL1Loss {
    fn default() -> Self {
        Self {
            reduction: Reduction::Mean,
            beta: 1.0,
        }
    }
}
impl SmoothL1Loss {
    pub fn f_forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(input.f_smooth_l1_loss(target, self.reduction, self.beta)?)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HuberLoss {
    pub reduction: Reduction,
    pub delta: f64,
}
impl Default for HuberLoss {
    fn default() -> Self {
        Self {
            reduction: Reduction::Mean,
            delta: 1.0,
        }
    }
}
impl HuberLoss {
    pub fn f_forward(&self, input: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(input.f_huber_loss(target, self.reduction, self.delta)?)
    }
}
