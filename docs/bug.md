# Known Bugs

## cuda-oxide rejects a constant atomic ordering in FlashAttention

At the default optimization level, `cargo oxide test -- --lib` can fail with `atomic ordering must be a compile-time constant` at the FlashAttention persistent scheduler's call to `fetch_add(1, AtomicOrdering::Relaxed)`. The Rust source passes an enum literal. The cuda-oxide MIR importer's `extract_ordering` function only accepts a direct `mir::Operand::Constant`, and the MIR generated at the default optimization level does not meet that requirement.

[Persistent scheduler source](../src/kernels/flash_attention/lowp_kernel.rs) · [cuda-oxide MIR importer](https://github.com/NVIDIA/cuda-rust/blob/main/cuda-oxide/crates/mir-importer/src/translator/terminator/intrinsics/atomic.rs)

The project sets `opt-level = 2` under `[profile.dev.package.trainkit]` in `Cargo.toml`. This applies to the `trainkit` package in development and default test builds and allows the existing relaxed atomic increment to compile for the GPU.

An upstream fix would let the MIR importer resolve temporary operands that it can prove constant while continuing to reject orderings selected at runtime. Remove the project workaround once an upstream fix is available and the default optimization level passes verification.
