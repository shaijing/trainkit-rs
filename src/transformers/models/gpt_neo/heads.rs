//! GPT-Neo task heads with Hugging Face checkpoint names.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor, nn};

use crate::transformers::{
    loss::{question_answering_loss, sequence_classification_loss, token_classification_loss},
    models::auto::{
        QuestionAnsweringInputs, QuestionAnsweringModel, QuestionAnsweringOutput,
        SequenceClassificationInputs, SequenceClassificationModel, SequenceClassificationOutput,
        TokenClassificationInputs, TokenClassificationModel, TokenClassificationOutput,
    },
};

use super::{GptNeoConfig, GptNeoModel, linear, project};

#[derive(Debug)]
pub struct GptNeoForSequenceClassification {
    pub transformer: GptNeoModel,
    score: nn::Linear,
}

impl GptNeoForSequenceClassification {
    pub fn new(path: &nn::Path<'_>, cfg: GptNeoConfig) -> Result<Self> {
        let transformer = GptNeoModel::new(&(path / "transformer"), cfg)?;
        let cfg = transformer.config();
        let score = linear(
            path / "score",
            cfg.hidden_size,
            cfg.label_count()?,
            false,
            cfg,
        );
        Ok(Self { transformer, score })
    }
}

impl SequenceClassificationModel for GptNeoForSequenceClassification {
    fn forward(
        &self,
        ids: &Tensor,
        options: SequenceClassificationInputs<'_>,
        train: bool,
    ) -> Result<SequenceClassificationOutput> {
        let (batch, seq) = ids.size2()?;
        let cfg = self.transformer.config();
        ensure!(
            cfg.pad_token_id.is_some() || batch == 1,
            "GPT-Neo batched classification requires pad_token_id"
        );
        let hidden = self
            .transformer
            .forward_with_options(ids, options.model, train)?;
        let scores = project(&hidden, &self.score)?;
        let labels = cfg.label_count()?;
        let logits = if let Some(pad) = cfg.pad_token_id {
            let positions = Tensor::f_arange(seq, (Kind::Int64, ids.device()))?;
            let last = ids
                .f_ne(pad)?
                .f_to_kind(Kind::Int64)?
                .f_mul(&positions)?
                .f_argmax(-1, false)?;
            scores
                .f_gather(
                    1,
                    &last
                        .f_reshape([batch, 1, 1])?
                        .f_expand([batch, 1, labels], true)?,
                    false,
                )?
                .f_squeeze_dim(1)?
        } else {
            scores.f_select(1, -1)?
        };
        let loss = options
            .labels
            .map(|target| sequence_classification_loss(&logits, target, labels, cfg.problem_type))
            .transpose()?;
        Ok(SequenceClassificationOutput { logits, loss })
    }
}

#[derive(Debug)]
pub struct GptNeoForTokenClassification {
    pub transformer: GptNeoModel,
    classifier: nn::Linear,
}

impl GptNeoForTokenClassification {
    pub fn new(path: &nn::Path<'_>, cfg: GptNeoConfig) -> Result<Self> {
        let transformer = GptNeoModel::new(&(path / "transformer"), cfg)?;
        let cfg = transformer.config();
        let classifier = linear(
            path / "classifier",
            cfg.hidden_size,
            cfg.label_count()?,
            true,
            cfg,
        );
        Ok(Self {
            transformer,
            classifier,
        })
    }
}

impl TokenClassificationModel for GptNeoForTokenClassification {
    fn forward(
        &self,
        ids: &Tensor,
        options: TokenClassificationInputs<'_>,
        train: bool,
    ) -> Result<TokenClassificationOutput> {
        let hidden = self
            .transformer
            .forward_with_options(ids, options.model, train)?;
        let dropout = self.transformer.config().classifier_dropout;
        let logits = project(&hidden.f_dropout(dropout, train)?, &self.classifier)?;
        let loss = options
            .labels
            .map(|labels| token_classification_loss(&logits, labels))
            .transpose()?;
        Ok(TokenClassificationOutput { logits, loss })
    }
}

#[derive(Debug)]
pub struct GptNeoForQuestionAnswering {
    pub transformer: GptNeoModel,
    qa_outputs: nn::Linear,
}

impl GptNeoForQuestionAnswering {
    pub fn new(path: &nn::Path<'_>, cfg: GptNeoConfig) -> Result<Self> {
        let transformer = GptNeoModel::new(&(path / "transformer"), cfg)?;
        let cfg = transformer.config();
        let qa_outputs = linear(path / "qa_outputs", cfg.hidden_size, 2, true, cfg);
        Ok(Self {
            transformer,
            qa_outputs,
        })
    }
}

impl QuestionAnsweringModel for GptNeoForQuestionAnswering {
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
