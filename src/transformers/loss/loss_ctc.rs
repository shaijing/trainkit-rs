//! CTC from batched ASR logits and padded transcripts.

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct CtcLossOptions {
    pub blank_token_id: i64,
    pub ignore_index: i64,
    pub reduction: Reduction,
    pub zero_infinity: bool,
}

impl Default for CtcLossOptions {
    fn default() -> Self {
        Self {
            blank_token_id: 0,
            ignore_index: -100,
            reduction: Reduction::Mean,
            zero_infinity: false,
        }
    }
}

/// Logits are [batch, time, vocabulary], labels are [batch, transcript], and
/// logit_lengths are [batch]. Blank and ignored labels are removed.
pub fn ctc_loss(
    logits: &Tensor,
    labels: &Tensor,
    logit_lengths: &Tensor,
    options: CtcLossOptions,
) -> Result<Tensor> {
    let (batch, time, classes) = logits.size3()?;
    let (label_batch, _) = labels.size2()?;
    ensure!(
        batch == label_batch
            && logit_lengths.size() == [batch]
            && time > 0
            && (0..classes).contains(&options.blank_token_id),
        "invalid CTC input shapes or blank token ID"
    );
    ensure!(
        matches!(labels.f_kind()?, Kind::Int | Kind::Int64)
            && matches!(logit_lengths.f_kind()?, Kind::Int | Kind::Int64),
        "CTC requires integer labels and lengths"
    );
    let labels = labels
        .f_to_device(logits.device())?
        .f_to_kind(Kind::Int64)?;
    let lengths = logit_lengths.f_to_kind(Kind::Int64)?;
    let mask = labels
        .f_ne(options.ignore_index)?
        .f_logical_and(&labels.f_ne(options.blank_token_id)?)?;
    let target_lengths = mask.f_sum_dim_intlist(&[-1i64][..], false, Kind::Int64)?;
    let targets = labels.f_masked_select(&mask)?;
    ensure!(
        targets
            .f_ge(0)?
            .f_logical_and(&targets.f_lt(classes)?)?
            .f_all()?
            .f_int64_value(&[])?
            != 0,
        "CTC label outside the vocabulary"
    );
    let log_probs = logits.f_log_softmax(-1, Kind::Float)?.f_transpose(0, 1)?;
    // Int64 targets select the native ATen CTC path without changing global cuDNN flags.
    Ok(Tensor::f_ctc_loss_tensor(
        &log_probs,
        &targets,
        &lengths,
        &target_lengths,
        options.blank_token_id,
        options.reduction,
        options.zero_infinity,
    )?)
}
