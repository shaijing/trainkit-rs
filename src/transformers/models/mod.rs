pub mod auto;
pub mod bert;
pub mod gpt2;
pub mod gpt_neo;

/// Model families available through the built-in Auto registries.
pub const MODEL_REGISTRATIONS: &[auto::ModelRegistration] = &[
    bert::REGISTRATION,
    gpt2::REGISTRATION,
    gpt_neo::REGISTRATION,
];
