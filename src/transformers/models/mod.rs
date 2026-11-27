pub mod auto;
pub mod bert;
pub mod gpt2;

/// Model families available through the built-in Auto registries.
pub const MODEL_REGISTRATIONS: &[auto::ModelRegistration] =
    &[bert::REGISTRATION, gpt2::REGISTRATION];
