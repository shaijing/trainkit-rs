# C++ Files

Place new C++ source and header files under `cpp/`. Organize them into subdirectories by subsystem and function. For example, put PyTorch bridge code for AMP, foreach, and FlashAttention in `cpp/torch/amp/`, `cpp/torch/foreach/`, and `cpp/torch/kernels/flash_attention/`, respectively.

# Oxide CUDA Kernels

Use `cargo oxide` for tasks involving Oxide CUDA kernels.
