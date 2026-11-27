//! Sequence and token classification, regression, and extractive QA.

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor};

use super::{CrossEntropyOptions, fixed_cross_entropy};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationProblemType {
    Regression,
    SingleLabelClassification,
    MultiLabelClassification,
}

pub fn sequence_classification_loss(
    logits: &Tensor,
    labels: &Tensor,
    num_labels: i64,
    problem_type: Option<ClassificationProblemType>,
) -> Result<Tensor> {
    sequence_classification_loss_with_options(
        logits,
        labels,
        num_labels,
        problem_type,
        Default::default(),
    )
}

pub fn sequence_classification_loss_with_options(
    logits: &Tensor,
    labels: &Tensor,
    num_labels: i64,
    problem_type: Option<ClassificationProblemType>,
    options: CrossEntropyOptions<'_>,
) -> Result<Tensor> {
    let (batch, classes) = logits.size2()?;
    ensure!(
        num_labels == classes && classes > 0,
        "classification num_labels must match logits"
    );
    let labels = labels.f_to_device(logits.device())?;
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
                    && labels.numel() == usize::try_from(batch)?,
                "classification requires one integer class ID per example"
            );
            fixed_cross_entropy(logits, &labels.f_reshape([-1])?, options)?
        }
        ClassificationProblemType::MultiLabelClassification => {
            ensure!(
                labels.f_is_floating_point()? && labels.size() == logits.size(),
                "multi-label targets must be floating point and match logits"
            );
            logits.f_binary_cross_entropy_with_logits(
                &labels,
                None::<&Tensor>,
                None::<&Tensor>,
                Reduction::Mean,
            )?
        }
    })
}

pub fn token_classification_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    token_classification_loss_with_options(logits, labels, Default::default())
}

pub fn token_classification_loss_with_options(
    logits: &Tensor,
    labels: &Tensor,
    options: CrossEntropyOptions<'_>,
) -> Result<Tensor> {
    let (batch, seq, classes) = logits.size3()?;
    ensure!(
        labels.size() == [batch, seq] && classes > 0,
        "token labels must match token dimensions"
    );
    fixed_cross_entropy(
        &logits.f_reshape([-1, classes])?.f_to_kind(Kind::Float)?,
        &labels.f_reshape([-1])?,
        options,
    )
}

pub fn question_answering_loss(
    start_logits: &Tensor,
    end_logits: &Tensor,
    start: Option<&Tensor>,
    end: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    question_answering_loss_with_options(start_logits, end_logits, start, end, Default::default())
}

/// Positions outside the input are clipped to the ignored sequence index.
pub fn question_answering_loss_with_options(
    start_logits: &Tensor,
    end_logits: &Tensor,
    start: Option<&Tensor>,
    end: Option<&Tensor>,
    mut options: CrossEntropyOptions<'_>,
) -> Result<Option<Tensor>> {
    let (start, end) = match (start, end) {
        (None, None) => return Ok(None),
        (Some(start), Some(end)) => (start, end),
        _ => anyhow::bail!("question answering requires both start and end positions"),
    };
    let (batch, seq) = start_logits.size2()?;
    ensure!(
        end_logits.size() == [batch, seq] && seq > 0,
        "QA logit shapes must match and be nonempty"
    );
    options.ignore_index = seq;
    let loss = |scores: &Tensor, targets: &Tensor| -> Result<Tensor> {
        ensure!(
            matches!(targets.f_kind()?, Kind::Int | Kind::Int64)
                && matches!(targets.size().as_slice(), [b] | [b, 1] if *b == batch),
            "QA positions must be integer [batch] or [batch, 1]"
        );
        fixed_cross_entropy(
            scores,
            &targets.f_reshape([batch])?.f_clamp(0, seq)?,
            options,
        )
    };
    Ok(Some(
        loss(start_logits, start)?
            .f_add(&loss(end_logits, end)?)?
            .f_div_scalar(2.0)?,
    ))
}

/// Selects the last non-padding logit per example for decoder classifiers.
pub(in crate::transformers) fn last_token_logits(
    logits: &Tensor,
    ids: &Tensor,
    pad: Option<i64>,
) -> Result<Tensor> {
    let (batch, seq, classes) = logits.size3()?;
    ensure!(
        ids.size() == [batch, seq] && seq > 0 && ids.device() == logits.device(),
        "token IDs must match classifier logits"
    );
    if let Some(pad) = pad {
        let positions = Tensor::f_arange(seq, (Kind::Int64, ids.device()))?;
        let index = ids
            .f_ne(pad)?
            .f_to_kind(Kind::Int64)?
            .f_mul(&positions)?
            .f_argmax(-1, false)?
            .f_reshape([batch, 1, 1])?
            .f_expand([batch, 1, classes], true)?;
        Ok(logits.f_gather(1, &index, false)?.f_squeeze_dim(1)?)
    } else {
        ensure!(
            batch == 1,
            "batched decoder classification requires pad_token_id"
        );
        Ok(logits.f_select(1, -1)?)
    }
}
