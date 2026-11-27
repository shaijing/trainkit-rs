use anyhow::Result;

use crate::transformers::models::auto::{AutoRegistry, ModelConfig, ModelRegistration};

use super::{
    Qwen3Config, Qwen3ForCausalLm, Qwen3ForQuestionAnswering, Qwen3ForSequenceClassification,
    Qwen3ForTokenClassification, Qwen3Model, backbone_alias, causal_alias, qa_alias,
};

pub const REGISTRATION: ModelRegistration = ModelRegistration {
    model_type: Qwen3Config::MODEL_TYPE,
    register,
};

fn register(registry: &mut AutoRegistry) -> Result<()> {
    registry.register_config::<Qwen3Config>()?;
    registry.register_model(Qwen3Model::new, Some(backbone_alias))?;
    registry.register_causal_lm_architecture(
        None,
        Qwen3ForCausalLm::new,
        Some(causal_alias),
        &["lm_head."],
    )?;
    registry.register_sequence_classification_architecture(
        None,
        Qwen3ForSequenceClassification::new,
        Some(causal_alias),
        &["score."],
    )?;
    registry.register_token_classification_architecture(
        None,
        Qwen3ForTokenClassification::new,
        Some(causal_alias),
        &["score."],
    )?;
    registry.register_question_answering_architecture(
        None,
        Qwen3ForQuestionAnswering::new,
        Some(qa_alias),
        &["qa_outputs."],
    )
}
