//! Causal and masked language modeling.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor};

use super::{CrossEntropyOptions, CrossEntropyReduction, fixed_cross_entropy};

/// Computes next-token cross-entropy with a zero result for all-ignored
/// batches, preserving TrainKit's original causal-model forward behavior.
pub fn causal_lm_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    causal_lm_loss_with_options(
        logits,
        labels,
        None,
        CrossEntropyOptions {
            reduction: CrossEntropyReduction::MeanOrZero,
            ..Default::default()
        },
    )
}

/// Computes next-token cross-entropy. With `shift_labels` supplied, every
/// provided label is matched to its existing logit position without shifting.
pub fn causal_lm_loss_with_options(
    logits: &Tensor,
    labels: &Tensor,
    shift_labels: Option<&Tensor>,
    options: CrossEntropyOptions<'_>,
) -> Result<Tensor> {
    let (batch, seq, vocab) = logits.size3()?;
    ensure!(
        seq > 0 && vocab > 0,
        "causal LM requires nonempty sequence and vocabulary dimensions"
    );
    let (scores, targets) = if let Some(shifted) = shift_labels {
        ensure!(
            shifted.size() == [batch, seq],
            "shift_labels must match token shape"
        );
        (logits.shallow_clone(), shifted.shallow_clone())
    } else {
        ensure!(
            labels.size() == [batch, seq],
            "causal LM labels must match token shape"
        );
        (
            logits.f_narrow(1, 0, seq - 1)?,
            labels.f_narrow(1, 1, seq - 1)?,
        )
    };
    fixed_cross_entropy(
        &scores.f_reshape([-1, vocab])?.f_to_kind(Kind::Float)?,
        &targets.f_reshape([-1])?,
        options,
    )
}

/// Computes masked-language-model loss with FP32 logits.
pub fn masked_lm_loss(
    logits: &Tensor,
    labels: &Tensor,
    options: CrossEntropyOptions<'_>,
) -> Result<Tensor> {
    super::token_classification_loss_with_options(logits, labels, options)
}
