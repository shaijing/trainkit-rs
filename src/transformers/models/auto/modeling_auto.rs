//! Task-specific model interfaces and local checkpoint factories.

use std::{fmt::Debug, path::Path};

use anyhow::Result;
use serde_json::{Map, Value};
use tch::{Device, Kind, Tensor, nn};

use super::{AutoConfig, AutoRegistry};

/// Options shared by the local pretrained model factories.
#[derive(Debug, Clone)]
pub struct AutoLoadOptions {
    pub device: Device,
    /// Parameter dtype. `None` keeps the default VarStore dtype.
    pub kind: Option<Kind>,
    /// JSON overrides for supported configuration properties.
    pub config_overrides: Map<String, Value>,
}

impl AutoLoadOptions {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            kind: None,
            config_overrides: Map::new(),
        }
    }
}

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
        Self::from_pretrained_with_options(directory, AutoLoadOptions::new(device))
    }

    pub fn from_pretrained_with_options(
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, Self)> {
        AutoRegistry::default().load_model_with_options(directory, options)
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
        Self::from_pretrained_with_options(directory, AutoLoadOptions::new(device))
    }

    pub fn from_pretrained_with_options(
        directory: impl AsRef<Path>,
        options: AutoLoadOptions,
    ) -> Result<(nn::VarStore, Self)> {
        AutoRegistry::default().load_causal_lm_with_options(directory, options)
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

#[derive(Debug, Clone, Copy, Default)]
pub struct MaskedLmInputs<'a> {
    pub model: ModelInputs<'a>,
    /// Token labels at their original positions. -100 skips a position.
    pub labels: Option<&'a Tensor>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SequenceClassificationInputs<'a> {
    pub model: ModelInputs<'a>,
    pub labels: Option<&'a Tensor>,
}

#[derive(Debug)]
pub struct MaskedLmOutput {
    pub logits: Tensor,
    pub loss: Option<Tensor>,
}

#[derive(Debug)]
pub struct SequenceClassificationOutput {
    pub logits: Tensor,
    pub loss: Option<Tensor>,
}

macro_rules! auto_task {
    ($trait:ident, $auto:ident, $inputs:ident, $output:ident, $build:ident, $load:ident) => {
        pub trait $trait: Debug + Send {
            fn forward(
                &self,
                input_ids: &Tensor,
                options: $inputs<'_>,
                train: bool,
            ) -> Result<$output>;
        }

        #[derive(Debug)]
        pub struct $auto {
            pub(super) config: AutoConfig,
            pub(super) model: Box<dyn $trait>,
        }

        impl $auto {
            pub fn from_config(path: &nn::Path<'_>, config: &AutoConfig) -> Result<Self> {
                AutoRegistry::default().$build(path, config)
            }

            pub fn from_pretrained(
                directory: impl AsRef<Path>,
                device: Device,
            ) -> Result<(nn::VarStore, Self)> {
                Self::from_pretrained_with_options(directory, AutoLoadOptions::new(device))
            }

            pub fn from_pretrained_with_options(
                directory: impl AsRef<Path>,
                options: AutoLoadOptions,
            ) -> Result<(nn::VarStore, Self)> {
                AutoRegistry::default().$load(directory, options)
            }

            pub fn config(&self) -> &AutoConfig {
                &self.config
            }

            pub fn forward_t(&self, input_ids: &Tensor, train: bool) -> Result<Tensor> {
                Ok(self
                    .forward_with_options(input_ids, $inputs::default(), train)?
                    .logits)
            }

            pub fn forward_with_options(
                &self,
                input_ids: &Tensor,
                options: $inputs<'_>,
                train: bool,
            ) -> Result<$output> {
                self.model.forward(input_ids, options, train)
            }
        }
    };
}

auto_task!(
    MaskedLanguageModel,
    AutoModelForMaskedLm,
    MaskedLmInputs,
    MaskedLmOutput,
    build_masked_lm,
    load_masked_lm
);
auto_task!(
    SequenceClassificationModel,
    AutoModelForSequenceClassification,
    SequenceClassificationInputs,
    SequenceClassificationOutput,
    build_sequence_classification,
    load_sequence_classification
);
