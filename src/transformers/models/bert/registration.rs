use anyhow::Result;

use crate::transformers::models::auto::{AutoRegistry, ModelConfig, ModelRegistration};

use super::{
    BertConfig, BertForMaskedLm, BertForQuestionAnswering, BertForSequenceClassification,
    BertForTokenClassification, BertModel, backbone_checkpoint_alias,
    heads::{masked_lm_checkpoint_alias, sequence_classifier_checkpoint_alias},
};

pub const REGISTRATION: ModelRegistration = ModelRegistration {
    model_type: BertConfig::MODEL_TYPE,
    register,
};

fn register(registry: &mut AutoRegistry) -> Result<()> {
    registry.register_config::<BertConfig>()?;
    registry.register_model(BertModel::new, Some(backbone_checkpoint_alias))?;
    registry.register_masked_lm_architecture(
        None,
        BertForMaskedLm::new,
        Some(masked_lm_checkpoint_alias),
        &["cls.predictions."],
    )?;
    registry.register_sequence_classification_architecture(
        None,
        BertForSequenceClassification::new,
        Some(sequence_classifier_checkpoint_alias),
        &["classifier."],
    )?;
    registry.register_token_classification_architecture(
        None,
        BertForTokenClassification::new,
        Some(sequence_classifier_checkpoint_alias),
        &["classifier."],
    )?;
    registry.register_question_answering_architecture(
        None,
        BertForQuestionAnswering::new,
        Some(sequence_classifier_checkpoint_alias),
        &["qa_outputs."],
    )?;
    Ok(())
}
