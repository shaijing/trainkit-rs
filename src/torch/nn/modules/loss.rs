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

#[derive(Debug, Clone, Copy)]
pub enum KlDivReduction {
    None,
    Mean,
    Sum,
    BatchMean,
}

#[derive(Debug, Clone, Copy)]
pub struct KlDivLoss {
    pub reduction: KlDivReduction,
    pub log_target: bool,
}

impl Default for KlDivLoss {
    fn default() -> Self {
        Self {
            reduction: KlDivReduction::Mean,
            log_target: false,
        }
    }
}

impl KlDivLoss {
    pub fn f_forward(&self, input_log_probs: &Tensor, target: &Tensor) -> Result<Tensor> {
        let reduction = match self.reduction {
            KlDivReduction::None => Reduction::None,
            KlDivReduction::Mean => Reduction::Mean,
            KlDivReduction::Sum | KlDivReduction::BatchMean => Reduction::Sum,
        };
        let loss = input_log_probs.f_kl_div(target, reduction, self.log_target)?;
        if matches!(self.reduction, KlDivReduction::BatchMean)
            && let Some(batch) = input_log_probs.size().first()
        {
            Ok(loss.f_div_scalar(*batch)?)
        } else {
            Ok(loss)
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CtcLoss {
    pub blank: i64,
    pub reduction: Reduction,
    pub zero_infinity: bool,
}

impl Default for CtcLoss {
    fn default() -> Self {
        Self {
            blank: 0,
            reduction: Reduction::Mean,
            zero_infinity: false,
        }
    }
}

impl CtcLoss {
    pub fn f_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        input_lengths: &Tensor,
        target_lengths: &Tensor,
    ) -> Result<Tensor> {
        Ok(Tensor::f_ctc_loss_tensor(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            self.blank,
            self.reduction,
            self.zero_infinity,
        )?)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TripletMarginLoss {
    pub margin: f64,
    pub p: f64,
    pub eps: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginLoss {
    fn default() -> Self {
        Self {
            margin: 1.0,
            p: 2.0,
            eps: 1e-6,
            swap: false,
            reduction: Reduction::Mean,
        }
    }
}

impl TripletMarginLoss {
    pub fn f_forward(
        &self,
        anchor: &Tensor,
        positive: &Tensor,
        negative: &Tensor,
    ) -> Result<Tensor> {
        anyhow::ensure!(
            self.margin.is_finite() && self.margin > 0.0,
            "triplet margin must be positive"
        );
        Ok(Tensor::f_triplet_margin_loss(
            anchor,
            positive,
            negative,
            self.margin,
            self.p,
            self.eps,
            self.swap,
            self.reduction,
        )?)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CosineEmbeddingLoss {
    pub margin: f64,
    pub reduction: Reduction,
}

impl Default for CosineEmbeddingLoss {
    fn default() -> Self {
        Self {
            margin: 0.0,
            reduction: Reduction::Mean,
        }
    }
}

impl CosineEmbeddingLoss {
    pub fn f_forward(&self, input1: &Tensor, input2: &Tensor, target: &Tensor) -> Result<Tensor> {
        Ok(Tensor::f_cosine_embedding_loss(
            input1,
            input2,
            target,
            self.margin,
            self.reduction,
        )?)
    }
}
