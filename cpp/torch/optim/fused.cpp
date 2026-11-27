#include <ATen/ops/_fused_adam.h>
#include <ATen/ops/_fused_adamw.h>
#include <ATen/ops/_fused_sgd.h>
#include <cstddef>
#include <vector>

#include "../error.h"

namespace {
using TensorPointers = const at::Tensor* const*;

std::vector<at::Tensor> tensors(TensorPointers pointers, std::size_t count) {
    std::vector<at::Tensor> list;
    list.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        list.push_back(*pointers[i]);
    }
    return list;
}
}

extern "C" const char* trainkit_fused_adam(
    std::size_t count, TensorPointers params, TensorPointers grads,
    TensorPointers means, TensorPointers variances, TensorPointers maxima, TensorPointers steps,
    double lr, double beta1, double beta2, double weight_decay, double eps, bool amsgrad,
    bool maximize, bool decoupled) noexcept {
    return trainkit::torch::run([&] {
        auto apply = [&](auto op) {
            op(tensors(params, count), tensors(grads, count), tensors(means, count),
               tensors(variances, count), tensors(maxima, amsgrad ? count : 0),
               tensors(steps, count), lr, beta1, beta2, weight_decay, eps, amsgrad, maximize);
        };
        // GradScaler unscales and decides whether to step the entire optimizer.
        if (decoupled) {
            apply([](auto&&... args) { at::_fused_adamw_(args...); });
        } else {
            apply([](auto&&... args) { at::_fused_adam_(args...); });
        }
    });
}

extern "C" const char* trainkit_fused_sgd(
    std::size_t count, TensorPointers params, TensorPointers grads, TensorPointers buffers,
    double weight_decay, double momentum, double lr, double dampening, bool nesterov, bool maximize,
    bool first_step) noexcept {
    return trainkit::torch::run([&] {
        at::_fused_sgd_(tensors(params, count), tensors(grads, count),
                        tensors(buffers, momentum != 0.0 ? count : 0), weight_decay, momentum,
                        lr, dampening, nesterov, maximize, first_step);
    });
}
