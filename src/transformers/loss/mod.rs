//! Shared Hugging Face task losses.

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

pub(super) fn causal_lm_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let (batch, seq, vocab) = logits.size3()?;
    ensure!(
        seq > 0
            && labels.size() == [batch, seq]
            && labels.device() == logits.device()
            && labels.f_kind()? == Kind::Int64,
        "causal LM labels must be int64 and match token shape and device"
    );
    let scores = logits
        .f_narrow(1, 0, seq - 1)?
        .f_reshape([-1, vocab])?
        .f_to_kind(Kind::Float)?;
    let targets = labels.f_narrow(1, 1, seq - 1)?.f_reshape([-1])?;
    let sum = scores.f_cross_entropy_loss(&targets, None::<&Tensor>, Reduction::Sum, -100, 0.0)?;
    Ok(sum.f_div(&targets.f_ne(-100)?.f_sum(Kind::Float)?.f_clamp_min(1.0)?)?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationProblemType {
    Regression,
    SingleLabelClassification,
    MultiLabelClassification,
}

pub(super) fn sequence_classification_loss(
    logits: &Tensor,
    labels: &Tensor,
    num_labels: i64,
    problem_type: Option<ClassificationProblemType>,
) -> Result<Tensor> {
    ensure!(
        labels.device() == logits.device(),
        "classification labels must be on the model device"
    );
    let kind = labels.f_kind()?;
    let problem = match problem_type {
        Some(problem) => problem,
        None if num_labels == 1 => ClassificationProblemType::Regression,
        None if matches!(kind, Kind::Int | Kind::Int64) => {
            ClassificationProblemType::SingleLabelClassification
        }
        None => ClassificationProblemType::MultiLabelClassification,
    };
    Ok(match problem {
        ClassificationProblemType::Regression => {
            let (logits, labels) = if num_labels == 1 {
                (logits.f_reshape([-1])?, labels.f_reshape([-1])?)
            } else {
                (logits.shallow_clone(), labels.shallow_clone())
            };
            ensure!(
                logits.size() == labels.size(),
                "regression labels must match logits"
            );
            logits.f_mse_loss(&labels.f_to_kind(logits.f_kind()?)?, Reduction::Mean)?
        }
        ClassificationProblemType::SingleLabelClassification => {
            ensure!(
                matches!(kind, Kind::Int | Kind::Int64)
                    && labels.numel() == logits.size()[0] as usize,
                "classification requires one integer class ID per example"
            );
            logits.f_cross_entropy_loss(
                &labels.f_reshape([-1])?.f_to_kind(Kind::Int64)?,
                None::<&Tensor>,
                Reduction::Mean,
                -100,
                0.0,
            )?
        }
        ClassificationProblemType::MultiLabelClassification => {
            ensure!(
                labels.f_is_floating_point()? && labels.size() == logits.size(),
                "multi-label targets must be floating point and match logits"
            );
            logits.f_binary_cross_entropy_with_logits(
                labels,
                None::<&Tensor>,
                None::<&Tensor>,
                Reduction::Mean,
            )?
        }
    })
}

pub(super) fn token_classification_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let (batch, seq, classes) = logits.size3()?;
    ensure!(
        labels.size() == [batch, seq]
            && labels.device() == logits.device()
            && labels.f_kind()? == Kind::Int64,
        "token classification labels must be int64 and match input shape and device"
    );
    Ok(logits.f_reshape([-1, classes])?.f_cross_entropy_loss(
        &labels.f_reshape([-1])?,
        None::<&Tensor>,
        Reduction::Mean,
        -100,
        0.0,
    )?)
}

pub(super) fn question_answering_loss(
    start_logits: &Tensor,
    end_logits: &Tensor,
    start: Option<&Tensor>,
    end: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    let (start, end) = match (start, end) {
        (None, None) => return Ok(None),
        (Some(start), Some(end)) => (start, end),
        _ => anyhow::bail!("question answering requires both start and end positions"),
    };
    let (batch, seq) = start_logits.size2()?;
    let loss = |scores: &Tensor, targets: &Tensor| -> Result<Tensor> {
        ensure!(
            targets.device() == scores.device()
                && targets.f_kind()? == Kind::Int64
                && matches!(targets.size().as_slice(), [b] | [b, 1] if *b == batch),
            "QA positions must be int64 [batch] or [batch,1] on the model device"
        );
        let targets = targets.f_reshape([batch])?.f_clamp(0, seq)?;
        Ok(scores.f_cross_entropy_loss(&targets, None::<&Tensor>, Reduction::Mean, seq, 0.0)?)
    };
    Ok(Some(
        loss(start_logits, start)?
            .f_add(&loss(end_logits, end)?)?
            .f_div_scalar(2.0)?,
    ))
}
