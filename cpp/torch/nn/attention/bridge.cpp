#include <ATen/ops/_flash_attention_forward.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <ATen/ops/_scaled_dot_product_attention_math.h>
#include <ATen/ops/_scaled_dot_product_flash_attention_for_cpu.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <cstdint>

#include "../../error.h"

namespace {
struct Inputs {
    const at::Tensor* query;
    const at::Tensor* key;
    const at::Tensor* value;
};

struct SdpaOptions {
    const at::Tensor* mask;
    double dropout_p;
    double scale;
    bool has_scale;
    bool causal;
    bool enable_gqa;
};

struct FlashOptions {
    const at::Tensor* cu_seqlens_q;
    const at::Tensor* cu_seqlens_k;
    const at::Tensor* seqused_k;
    const at::Tensor* alibi_slopes;
    const at::Tensor* block_table;
    int64_t max_q;
    int64_t max_k;
    int64_t window_left;
    int64_t window_right;
    int64_t num_splits;
    double dropout_p;
    double scale;
    bool has_scale;
    bool causal;
    bool return_debug_mask;
};

std::optional<at::Tensor> optional_tensor(const at::Tensor* tensor) {
    return tensor ? std::optional(*tensor) : std::nullopt;
}

std::optional<double> optional_scale(double scale, bool present) {
    return present ? std::optional(scale) : std::nullopt;
}

std::optional<int64_t> optional_length(int64_t value) {
    return value < 0 ? std::nullopt : std::optional(value);
}

template <typename... Ts>
void write_outputs(at::Tensor* const* out, std::tuple<Ts...> result) {
    std::apply([&](auto&&... tensors) { ((*(*out++) = std::move(tensors)), ...); }, std::move(result));
}
}

extern "C" const char* trainkit_sdpa(
    const Inputs& input, const SdpaOptions& options, at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        out = at::scaled_dot_product_attention(
            *input.query, *input.key, *input.value, optional_tensor(options.mask),
            options.dropout_p, options.causal, optional_scale(options.scale, options.has_scale),
            options.enable_gqa);
    });
}

extern "C" const char* trainkit_sdpa_backend(
    const Inputs& input, const SdpaOptions& options, int64_t& out) noexcept {
    return trainkit::torch::run([&] {
        out = at::_fused_sdp_choice(
            *input.query, *input.key, *input.value, optional_tensor(options.mask),
            options.dropout_p, options.causal, optional_scale(options.scale, options.has_scale),
            options.enable_gqa);
    });
}

extern "C" const char* trainkit_sdpa_math(
    const Inputs& input, const SdpaOptions& options, at::Tensor* const* out) noexcept {
    return trainkit::torch::run([&] {
        write_outputs(out, at::_scaled_dot_product_attention_math(
            *input.query, *input.key, *input.value, optional_tensor(options.mask),
            options.dropout_p, options.causal, std::nullopt,
            optional_scale(options.scale, options.has_scale), options.enable_gqa));
    });
}

extern "C" const char* trainkit_sdpa_flash_cpu(
    const Inputs& input, const SdpaOptions& options, at::Tensor* const* out) noexcept {
    return trainkit::torch::run([&] {
        TORCH_CHECK(!options.enable_gqa, "CPU FlashAttention does not support enable_gqa");
        write_outputs(out, at::_scaled_dot_product_flash_attention_for_cpu(
            *input.query, *input.key, *input.value, options.dropout_p, options.causal,
            optional_tensor(options.mask), optional_scale(options.scale, options.has_scale)));
    });
}

extern "C" const char* trainkit_native_flash_attention_forward(
    const Inputs& input, const FlashOptions& options, at::Tensor* const* out) noexcept {
    return trainkit::torch::run([&] {
        write_outputs(out, at::_flash_attention_forward(
            *input.query, *input.key, *input.value, optional_tensor(options.cu_seqlens_q),
            optional_tensor(options.cu_seqlens_k), options.max_q, options.max_k, options.dropout_p,
            options.causal, options.return_debug_mask, optional_scale(options.scale, options.has_scale),
            optional_length(options.window_left), optional_length(options.window_right),
            optional_tensor(options.seqused_k), optional_tensor(options.alibi_slopes),
            optional_tensor(options.block_table), optional_length(options.num_splits)));
    });
}
