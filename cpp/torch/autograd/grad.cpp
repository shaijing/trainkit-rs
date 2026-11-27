#include <torch/csrc/autograd/autograd.h>
#include <cstddef>

#include "../error.h"

namespace {
torch::autograd::variable_list tensors(const at::Tensor* const* handles, std::size_t count) {
    torch::autograd::variable_list result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        result.push_back(handles[i] ? *handles[i] : at::Tensor());
    }
    return result;
}
}

extern "C" const char* trainkit_autograd_grad(
    const at::Tensor* const* outputs, std::size_t output_count,
    const at::Tensor* const* inputs, std::size_t input_count,
    const at::Tensor* const* grad_outputs, std::size_t grad_output_count,
    bool has_retain_graph, bool retain_graph, bool create_graph, bool allow_unused,
    at::Tensor* const* out) noexcept {
    return trainkit::torch::run([&] {
        auto result = torch::autograd::grad(
            tensors(outputs, output_count), tensors(inputs, input_count),
            tensors(grad_outputs, grad_output_count),
            has_retain_graph ? std::optional(retain_graph) : std::nullopt,
            create_graph, allow_unused);
        TORCH_CHECK(result.size() == input_count, "unexpected number of autograd gradients");
        for (std::size_t i = 0; i < result.size(); ++i) {
            *out[i] = std::move(result[i]);
        }
    });
}
