//! BERT masked language modeling and sequence classification heads.

use anyhow::{Result, ensure};
use tch::{Kind, Reduction, Tensor, nn};

use crate::transformers::models::auto::{
    MaskedLanguageModel, MaskedLmInputs, MaskedLmOutput, SequenceClassificationInputs,
    SequenceClassificationModel, SequenceClassificationOutput,
};

use super::{BertConfig, BertModel, BertProblemType, Dropout, activate, layer_norm, linear};

#[derive(Debug)]
pub struct BertForMaskedLm {
    pub bert: BertModel,
    dense: nn::Linear,
    norm: nn::LayerNorm,
    decoder_weight: Option<Tensor>,
    bias: Tensor,
}

impl BertForMaskedLm {
    pub fn new(path: &nn::Path<'_>, config: BertConfig) -> Result<Self> {
        let bert = BertModel::new_with_pooling(&(path / "bert"), config, false)?;
        let config = bert.config();
        let predictions = path / "cls" / "predictions";
        let transform = &predictions / "transform";
        let dense = linear(
            &transform / "dense",
            config.hidden_size,
            config.hidden_size,
            config,
        );
        let norm = layer_norm(&transform / "LayerNorm", config);
        let decoder_weight = (!config.tie_word_embeddings)
            .then(|| {
                (&predictions / "decoder").f_var(
                    "weight",
                    &[config.vocab_size, config.hidden_size],
                    super::normal(config),
                )
            })
            .transpose()?;
        let bias = predictions.f_zeros("bias", &[config.vocab_size])?;
        Ok(Self {
            bert,
            dense,
            norm,
            decoder_weight,
            bias,
        })
    }

    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: MaskedLmInputs<'_>,
        train: bool,
    ) -> Result<MaskedLmOutput> {
        let hidden = self.bert.forward_hidden(input_ids, options.model, train)?;
        let hidden = activate(&hidden.apply(&self.dense), self.bert.config()).apply(&self.norm);
        let weight = self
            .decoder_weight
            .as_ref()
            .unwrap_or(&self.bert.embeddings.word.ws);
        let logits = hidden.f_linear(weight, Some(&self.bias))?;
        let loss = options
            .labels
            .map(|labels| -> Result<_> {
                ensure!(
                    labels.size() == input_ids.size()
                        && labels.device() == logits.device()
                        && labels.f_kind()? == Kind::Int64,
                    "masked LM labels must be int64 and match input shape and device"
                );
                let scores = logits.f_reshape([-1, self.bert.config().vocab_size])?;
                Ok(scores.f_cross_entropy_loss(
                    &labels.f_reshape([-1])?,
                    None::<&Tensor>,
                    Reduction::Mean,
                    -100,
                    0.0,
                )?)
            })
            .transpose()?;
        Ok(MaskedLmOutput { logits, loss })
    }
}

impl MaskedLanguageModel for BertForMaskedLm {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: MaskedLmInputs<'_>,
        train: bool,
    ) -> Result<MaskedLmOutput> {
        self.forward_with_options(input_ids, options, train)
    }
}

pub(in crate::transformers::models) fn masked_lm_checkpoint_alias(name: &str) -> Option<String> {
    match name {
        "cls.predictions.bias" => Some("cls.predictions.decoder.bias".into()),
        "bert.embeddings.word_embeddings.weight" => Some("cls.predictions.decoder.weight".into()),
        _ => None,
    }
}

#[derive(Debug)]
pub struct BertForSequenceClassification {
    pub bert: BertModel,
    classifier: nn::Linear,
    dropout: Dropout,
    num_labels: i64,
}

impl BertForSequenceClassification {
    pub fn new(path: &nn::Path<'_>, config: BertConfig) -> Result<Self> {
        let bert = BertModel::new(&(path / "bert"), config)?;
        let config = bert.config();
        let num_labels = config.label_count()?;
        let classifier = linear(path / "classifier", config.hidden_size, num_labels, config);
        let dropout = Dropout {
            p: config
                .classifier_dropout
                .unwrap_or(config.hidden_dropout_prob),
        };
        Ok(Self {
            bert,
            classifier,
            dropout,
            num_labels,
        })
    }

    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: SequenceClassificationInputs<'_>,
        train: bool,
    ) -> Result<SequenceClassificationOutput> {
        let pooled = self
            .bert
            .forward_with_options(input_ids, options.model, train)?
            .pooler_output
            .expect("sequence classifier uses a pooler");
        let logits = pooled.apply_t(&self.dropout, train).apply(&self.classifier);
        let loss = options
            .labels
            .map(|labels| self.loss(&logits, labels))
            .transpose()?;
        Ok(SequenceClassificationOutput { logits, loss })
    }

    fn loss(&self, logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
        ensure!(
            labels.device() == logits.device(),
            "classification labels must be on the model device"
        );
        let kind = labels.f_kind()?;
        let problem = match self.bert.config().problem_type {
            Some(problem) => problem,
            None if self.num_labels == 1 => BertProblemType::Regression,
            None if matches!(kind, Kind::Int | Kind::Int64) => {
                BertProblemType::SingleLabelClassification
            }
            None => BertProblemType::MultiLabelClassification,
        };
        Ok(match problem {
            BertProblemType::Regression => {
                let (logits, labels) = if self.num_labels == 1 {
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
            BertProblemType::SingleLabelClassification => {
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
            BertProblemType::MultiLabelClassification => {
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
}

impl SequenceClassificationModel for BertForSequenceClassification {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: SequenceClassificationInputs<'_>,
        train: bool,
    ) -> Result<SequenceClassificationOutput> {
        self.forward_with_options(input_ids, options, train)
    }
}

pub(in crate::transformers::models) fn sequence_classifier_checkpoint_alias(
    name: &str,
) -> Option<String> {
    name.strip_prefix("bert.").map(str::to_owned)
}

#[derive(Debug)]
pub struct BertForTokenClassification {
    pub bert: BertModel,
    classifier: nn::Linear,
    dropout: Dropout,
}

impl BertForTokenClassification {
    pub fn new(path: &nn::Path<'_>, config: BertConfig) -> Result<Self> {
        let bert = BertModel::new_with_pooling(&(path / "bert"), config, false)?;
        let cfg = bert.config();
        let classifier = linear(
            path / "classifier",
            cfg.hidden_size,
            cfg.label_count()?,
            cfg,
        );
        let dropout = Dropout {
            p: cfg.classifier_dropout.unwrap_or(cfg.hidden_dropout_prob),
        };
        Ok(Self {
            bert,
            classifier,
            dropout,
        })
    }
}

impl super::super::auto::TokenClassificationModel for BertForTokenClassification {
    fn forward(
        &self,
        ids: &Tensor,
        options: super::super::auto::TokenClassificationInputs<'_>,
        train: bool,
    ) -> Result<super::super::auto::TokenClassificationOutput> {
        let hidden = self.bert.forward_hidden(ids, options.model, train)?;
        let logits = hidden.apply_t(&self.dropout, train).apply(&self.classifier);
        let loss = options
            .labels
            .map(|labels| -> Result<_> {
                ensure!(
                    labels.size() == ids.size()
                        && labels.device() == logits.device()
                        && labels.f_kind()? == Kind::Int64,
                    "token classification labels must be int64 and match input shape and device"
                );
                Ok(logits
                    .f_reshape([-1, logits.size()[2]])?
                    .f_cross_entropy_loss(
                        &labels.f_reshape([-1])?,
                        None::<&Tensor>,
                        Reduction::Mean,
                        -100,
                        0.0,
                    )?)
            })
            .transpose()?;
        Ok(super::super::auto::TokenClassificationOutput { logits, loss })
    }
}

#[derive(Debug)]
pub struct BertForQuestionAnswering {
    pub bert: BertModel,
    qa_outputs: nn::Linear,
}

impl BertForQuestionAnswering {
    pub fn new(path: &nn::Path<'_>, config: BertConfig) -> Result<Self> {
        ensure!(
            config.label_count()? == 2,
            "BERT question answering requires two output channels"
        );
        let bert = BertModel::new_with_pooling(&(path / "bert"), config, false)?;
        let cfg = bert.config();
        let qa_outputs = linear(path / "qa_outputs", cfg.hidden_size, 2, cfg);
        Ok(Self { bert, qa_outputs })
    }
}

impl super::super::auto::QuestionAnsweringModel for BertForQuestionAnswering {
    fn forward(
        &self,
        ids: &Tensor,
        options: super::super::auto::QuestionAnsweringInputs<'_>,
        train: bool,
    ) -> Result<super::super::auto::QuestionAnsweringOutput> {
        let hidden = self.bert.forward_hidden(ids, options.model, train)?;
        let logits = hidden.apply(&self.qa_outputs);
        let start_logits = logits.f_select(-1, 0)?;
        let end_logits = logits.f_select(-1, 1)?;
        let loss = match (options.start_positions, options.end_positions) {
            (None, None) => None,
            (Some(start), Some(end)) => {
                let (batch, seq) = ids.size2()?;
                let loss = |scores: &Tensor, targets: &Tensor| -> Result<Tensor> {
                    ensure!(
                        targets.device() == ids.device()
                            && targets.f_kind()? == Kind::Int64
                            && matches!(targets.size().as_slice(), [b] | [b, 1] if *b == batch),
                        "QA positions must be int64 [batch] or [batch,1] on the model device"
                    );
                    let targets = targets.f_reshape([batch])?.f_clamp(0, seq)?;
                    Ok(scores.f_cross_entropy_loss(
                        &targets,
                        None::<&Tensor>,
                        Reduction::Mean,
                        seq,
                        0.0,
                    )?)
                };
                Some(
                    loss(&start_logits, start)?
                        .f_add(&loss(&end_logits, end)?)?
                        .f_div_scalar(2.0)?,
                )
            }
            _ => anyhow::bail!("question answering requires both start and end positions"),
        };
        Ok(super::super::auto::QuestionAnsweringOutput {
            start_logits,
            end_logits,
            loss,
        })
    }
}
