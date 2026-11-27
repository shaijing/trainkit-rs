//! Shared loss functions for Hugging Face-style model heads and training loops.

mod classification;
mod language_model;
pub mod loss_ctc;
pub mod loss_for_object_detection;
mod segmentation;
#[cfg(test)]
mod tests;

pub(super) use classification::last_token_logits;
pub use classification::*;
pub use language_model::*;
pub use loss_ctc::{CtcLossOptions, ctc_loss};
pub use segmentation::{SemanticSegmentationOptions, semantic_segmentation_loss};

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

#[derive(Debug, Clone, Copy)]
pub enum BatchItems<'a> {
    Count(u64),
    Tensor(&'a Tensor),
}

#[derive(Debug, Clone, Copy, Default)]
pub enum CrossEntropyReduction<'a> {
    /// ATen mean reduction. An all-ignored batch produces NaN.
    #[default]
    Mean,
    Sum,
    /// Divides the summed loss by an external count, as used for gradient accumulation.
    BatchItems(BatchItems<'a>),
    /// Like mean, with a differentiable zero for all-ignored batches.
    MeanOrZero,
}

#[derive(Debug, Clone, Copy)]
pub struct CrossEntropyOptions<'a> {
    pub reduction: CrossEntropyReduction<'a>,
    pub ignore_index: i64,
}

impl Default for CrossEntropyOptions<'_> {
    fn default() -> Self {
        Self {
            reduction: CrossEntropyReduction::Mean,
            ignore_index: -100,
        }
    }
}

/// Cross-entropy with the same external-normalizer behavior as Transformers'
/// `fixed_cross_entropy`. Integer targets may start on a different device.
pub fn fixed_cross_entropy(
    logits: &Tensor,
    labels: &Tensor,
    options: CrossEntropyOptions<'_>,
) -> Result<Tensor> {
    ensure!(
        matches!(labels.f_kind()?, Kind::Int | Kind::Int64),
        "cross entropy requires integer class labels"
    );
    let labels = labels
        .f_to_device(logits.device())?
        .f_to_kind(Kind::Int64)?;
    let reduction = match options.reduction {
        CrossEntropyReduction::Mean => Reduction::Mean,
        _ => Reduction::Sum,
    };
    let loss = logits.f_cross_entropy_loss(
        &labels,
        None::<&Tensor>,
        reduction,
        options.ignore_index,
        0.0,
    )?;
    Ok(match options.reduction {
        CrossEntropyReduction::Mean | CrossEntropyReduction::Sum => loss,
        CrossEntropyReduction::MeanOrZero => loss.f_div(
            &labels
                .f_ne(options.ignore_index)?
                .f_sum(Kind::Int64)?
                .f_clamp_min(1)?,
        )?,
        CrossEntropyReduction::BatchItems(BatchItems::Count(n)) => loss.f_div_scalar(n as f64)?,
        CrossEntropyReduction::BatchItems(BatchItems::Tensor(count)) => {
            ensure!(count.dim() == 0, "batch item count must be a scalar tensor");
            loss.f_div(&count.f_to_device(loss.device())?)?
        }
    })
}
