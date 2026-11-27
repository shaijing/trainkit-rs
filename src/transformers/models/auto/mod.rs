//! Hugging Face-style model factories for local configurations and weights.

pub(crate) mod checkpoint;
pub mod configuration_auto;
mod model_registry;
pub mod modeling_auto;
pub mod snapshot;
pub mod tokenization_auto;
mod tokenizer_registry;

pub use configuration_auto::{AutoConfig, ModelConfig};
pub use modeling_auto::*;
pub use snapshot::{HubSnapshot, ModelSource, ResolvedSnapshot, SnapshotAssets};
pub use tokenization_auto::{AutoTokenizer, TokenizerBatch, TokenizerOptions, TokenizerPadding};
pub use tokenizer_registry::{
    TOKENIZER_MAPPING_NAMES, TokenizerLoader, TokenizerRegistration, TokenizerRegistry,
};

pub use checkpoint::{
    CheckpointAlias, CheckpointLoadError, LoadingInfo, LoadingPolicy, WeightMismatch,
    save_pretrained, save_pretrained_with_tokenizer,
};

pub use model_registry::{AutoRegistry, ModelRegistration};

#[cfg(test)]
mod tests;
