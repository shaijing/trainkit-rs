//! Task heads for the dense Qwen3 backbone.

use anyhow::Result;
use tch::{Tensor, nn};

use crate::transformers::{
    loss::{
        last_token_logits, question_answering_loss, sequence_classification_loss,
        token_classification_loss,
    },
    models::auto::{
        QuestionAnsweringInputs, QuestionAnsweringModel, QuestionAnsweringOutput,
        SequenceClassificationInputs, SequenceClassificationModel, SequenceClassificationOutput,
        TokenClassificationInputs, TokenClassificationModel, TokenClassificationOutput,
    },
};

use super::{Qwen3Config, Qwen3Model, linear, project};

#[derive(Debug)]
pub struct Qwen3ForSequenceClassification {
    pub model: Qwen3Model,
    score: nn::Linear,
}

impl Qwen3ForSequenceClassification {
    pub fn new(path: &nn::Path<'_>, cfg: Qwen3Config) -> Result<Self> {
        let model = Qwen3Model::new(&(path / "model"), cfg)?;
        let cfg = model.config();
        let score = linear(
            path / "score",
            cfg.hidden_size,
            cfg.label_count()?,
            false,
            cfg,
        );
        Ok(Self { model, score })
    }
}

impl SequenceClassificationModel for Qwen3ForSequenceClassification {
    fn forward(
        &self,
        ids: &Tensor,
        options: SequenceClassificationInputs<'_>,
        train: bool,
    ) -> Result<SequenceClassificationOutput> {
        let cfg = self.model.config();
        let hidden = self.model.forward_with_options(ids, options.model, train)?;
        let logits = last_token_logits(&project(&hidden, &self.score)?, ids, cfg.pad_token_id)?;
        let loss = options
            .labels
            .map(|labels| {
                sequence_classification_loss(&logits, labels, logits.size()[1], cfg.problem_type)
            })
            .transpose()?;
        Ok(SequenceClassificationOutput { logits, loss })
    }
}

#[derive(Debug)]
pub struct Qwen3ForTokenClassification {
    pub model: Qwen3Model,
    score: nn::Linear,
    dropout: f64,
}

impl Qwen3ForTokenClassification {
    pub fn new(path: &nn::Path<'_>, cfg: Qwen3Config) -> Result<Self> {
        let model = Qwen3Model::new(&(path / "model"), cfg)?;
        let cfg = model.config();
        let score = linear(
            path / "score",
            cfg.hidden_size,
            cfg.label_count()?,
            cfg.token_classification_bias,
            cfg,
        );
        let dropout = cfg.classifier_dropout.or(cfg.hidden_dropout).unwrap_or(0.1);
        Ok(Self {
            model,
            score,
            dropout,
        })
    }
}

impl TokenClassificationModel for Qwen3ForTokenClassification {
    fn forward(
        &self,
        ids: &Tensor,
        options: TokenClassificationInputs<'_>,
        train: bool,
    ) -> Result<TokenClassificationOutput> {
        let hidden = self.model.forward_with_options(ids, options.model, train)?;
        let logits = project(&hidden.f_dropout(self.dropout, train)?, &self.score)?;
        let loss = options
            .labels
            .map(|labels| token_classification_loss(&logits, labels))
            .transpose()?;
        Ok(TokenClassificationOutput { logits, loss })
    }
}

#[derive(Debug)]
pub struct Qwen3ForQuestionAnswering {
    pub transformer: Qwen3Model,
    qa_outputs: nn::Linear,
}

impl Qwen3ForQuestionAnswering {
    pub fn new(path: &nn::Path<'_>, cfg: Qwen3Config) -> Result<Self> {
        let transformer = Qwen3Model::new(&(path / "transformer"), cfg)?;
        let cfg = transformer.config();
        let qa_outputs = linear(path / "qa_outputs", cfg.hidden_size, 2, true, cfg);
        Ok(Self {
            transformer,
            qa_outputs,
        })
    }
}

impl QuestionAnsweringModel for Qwen3ForQuestionAnswering {
    fn forward(
        &self,
        ids: &Tensor,
        options: QuestionAnsweringInputs<'_>,
        train: bool,
    ) -> Result<QuestionAnsweringOutput> {
        let hidden = self
            .transformer
            .forward_with_options(ids, options.model, train)?;
        let logits = project(&hidden, &self.qa_outputs)?;
        let start_logits = logits.f_select(-1, 0)?.f_contiguous()?;
        let end_logits = logits.f_select(-1, 1)?.f_contiguous()?;
        let loss = question_answering_loss(
            &start_logits,
            &end_logits,
            options.start_positions,
            options.end_positions,
        )?;
        Ok(QuestionAnsweringOutput {
            start_logits,
            end_logits,
            loss,
        })
    }
}
