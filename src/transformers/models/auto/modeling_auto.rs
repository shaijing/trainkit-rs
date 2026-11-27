//! Task-specific model interfaces and local checkpoint factories.

use std::{fmt::Debug, path::Path};

use anyhow::Result;
use tch::{Device, Tensor, nn};

use super::{AutoConfig, AutoRegistry};

#[derive(Debug, Clone, Copy, Default)]
pub struct ModelInputs<'a> {
    pub attention_mask: Option<&'a Tensor>,
    pub position_ids: Option<&'a Tensor>,
    pub token_type_ids: Option<&'a Tensor>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CausalLmInputs<'a> {
    pub attention_mask: Option<&'a Tensor>,
    pub position_ids: Option<&'a Tensor>,
    pub token_type_ids: Option<&'a Tensor>,
    /// Unshifted token labels, with -100 denoting ignored labels.
    pub labels: Option<&'a Tensor>,
}

impl<'a> From<CausalLmInputs<'a>> for ModelInputs<'a> {
    fn from(input: CausalLmInputs<'a>) -> Self {
        Self {
            attention_mask: input.attention_mask,
            position_ids: input.position_ids,
            token_type_ids: input.token_type_ids,
        }
    }
}

#[derive(Debug)]
pub struct BaseModelOutput {
    pub last_hidden_state: Tensor,
}

#[derive(Debug)]
pub struct CausalLmOutput {
    pub logits: Tensor,
    pub loss: Option<Tensor>,
}

/// Common token-ID input interface for text backbones.
pub trait BaseModel: Debug + Send {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<BaseModelOutput>;
}

/// Common forward interface for causal language models.
pub trait CausalLanguageModel: Debug + Send {
    fn forward(
        &self,
        input_ids: &Tensor,
        options: CausalLmInputs<'_>,
        train: bool,
    ) -> Result<CausalLmOutput>;
}

#[derive(Debug)]
pub struct AutoModel {
    pub(super) config: AutoConfig,
    pub(super) model: Box<dyn BaseModel>,
}

impl AutoModel {
    pub fn from_config(path: &nn::Path<'_>, config: &AutoConfig) -> Result<Self> {
        AutoRegistry::default().build_model(path, config)
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        AutoRegistry::default().load_model(directory, device)
    }

    pub fn config(&self) -> &AutoConfig {
        &self.config
    }

    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        Ok(self
            .forward_with_options(input_ids, ModelInputs::default(), train)?
            .last_hidden_state)
    }

    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: ModelInputs<'_>,
        train: bool,
    ) -> Result<BaseModelOutput> {
        self.model.forward(input_ids, options, train)
    }
}

#[derive(Debug)]
pub struct AutoModelForCausalLm {
    pub(super) config: AutoConfig,
    pub(super) model: Box<dyn CausalLanguageModel>,
}

impl AutoModelForCausalLm {
    pub fn from_config(path: &nn::Path<'_>, config: &AutoConfig) -> Result<Self> {
        AutoRegistry::default().build_causal_lm(path, config)
    }

    pub fn from_pretrained(
        directory: impl AsRef<Path>,
        device: Device,
    ) -> Result<(nn::VarStore, Self)> {
        AutoRegistry::default().load_causal_lm(directory, device)
    }

    pub fn config(&self) -> &AutoConfig {
        &self.config
    }

    pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
        Ok(self
            .forward_with_options(input_ids, CausalLmInputs::default(), train)?
            .logits)
    }

    pub fn forward_with_options(
        &self,
        input_ids: &Tensor,
        options: CausalLmInputs<'_>,
        train: bool,
    ) -> Result<CausalLmOutput> {
        self.model.forward(input_ids, options, train)
    }
}
