use anyhow::Result;

use crate::transformers::models::auto::{AutoRegistry, ModelConfig, ModelRegistration};

use super::{
    Gpt2Config, Gpt2LmHeadModel, Gpt2Model, backbone_checkpoint_alias, lm_checkpoint_alias,
};

pub const REGISTRATION: ModelRegistration = ModelRegistration {
    model_type: Gpt2Config::MODEL_TYPE,
    register,
};

fn register(registry: &mut AutoRegistry) -> Result<()> {
    registry.register_config::<Gpt2Config>()?;
    registry.register_model(Gpt2Model::new, Some(backbone_checkpoint_alias))?;
    registry.register_causal_lm(Gpt2LmHeadModel::new, Some(lm_checkpoint_alias))
}
