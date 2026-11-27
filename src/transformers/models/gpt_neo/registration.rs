use anyhow::Result;

use crate::transformers::models::auto::{AutoRegistry, ModelConfig, ModelRegistration};

use super::{
    GptNeoConfig, GptNeoForCausalLm, GptNeoForQuestionAnswering, GptNeoForSequenceClassification,
    GptNeoForTokenClassification, GptNeoModel, backbone_alias, causal_alias,
};

pub const REGISTRATION: ModelRegistration = ModelRegistration {
    model_type: GptNeoConfig::MODEL_TYPE,
    register,
};

fn register(registry: &mut AutoRegistry) -> Result<()> {
    registry.register_config::<GptNeoConfig>()?;
    registry.register_model(GptNeoModel::new, Some(backbone_alias))?;
    registry.register_causal_lm_architecture(
        None,
        GptNeoForCausalLm::new,
        Some(causal_alias),
        &["lm_head."],
    )?;
    registry.register_sequence_classification_architecture(
        None,
        GptNeoForSequenceClassification::new,
        Some(causal_alias),
        &["score."],
    )?;
    registry.register_token_classification_architecture(
        None,
        GptNeoForTokenClassification::new,
        Some(causal_alias),
        &["classifier."],
    )?;
    registry.register_question_answering_architecture(
        None,
        GptNeoForQuestionAnswering::new,
        Some(causal_alias),
        &["qa_outputs."],
    )
}
