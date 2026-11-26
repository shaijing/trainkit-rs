#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_addcdiv.h>
#include <ATen/ops/_foreach_addcmul.h>
#include <ATen/ops/_foreach_div.h>
#include <ATen/ops/_foreach_lerp.h>
#include <ATen/ops/_foreach_maximum.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_neg.h>
#include <ATen/ops/_foreach_sqrt.h>
#include <ATen/core/Tensor.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

using at::Tensor;

namespace {
thread_local char error[2048];

template <typename F>
const char* run(F update) noexcept {
    try {
        update();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown ATen exception");
    }
    return error;
}

struct SgdItem {
    const Tensor* param;
    const Tensor* grad;
    Tensor* buffer;
};

struct AdamItem {
    const Tensor* param;
    const Tensor* grad;
    const Tensor* mean;
    const Tensor* variance;
    const Tensor* maximum;
    std::uint64_t step;
};
}

extern "C" const char* can_sgd_foreach(
    const SgdItem* items, std::size_t count, double lr, double momentum,
    double dampening, double decay, bool nesterov, bool maximize
) noexcept {
    return run([&] {
        std::vector<Tensor> params, grads, buffers;
        params.reserve(count);
        grads.reserve(count);
        buffers.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            params.push_back(*items[i].param);
            grads.push_back(*items[i].grad);
        }
        if (maximize) {
            grads = at::_foreach_neg(grads);
        }
        if (decay != 0) {
            grads = at::_foreach_add(grads, params, decay);
        }
        if (momentum != 0) {
            std::vector<Tensor> previous, previous_grads;
            for (std::size_t i = 0; i < count; ++i) {
                const Tensor& buffer = *items[i].buffer;
                if (buffer.defined()) {
                    previous.push_back(buffer);
                    previous_grads.push_back(grads[i]);
                    buffers.push_back(buffer);
                } else {
                    buffers.push_back(grads[i].clone());
                }
            }
            if (!previous.empty()) {
                at::_foreach_mul_(previous, momentum);
                at::_foreach_add_(previous, previous_grads, 1 - dampening);
            }
            if (nesterov) {
                grads = at::_foreach_add(grads, buffers, momentum);
            }
        }
        at::_foreach_add_(params, momentum != 0 && !nesterov ? buffers : grads, -lr);
        for (std::size_t i = 0; i < buffers.size(); ++i) {
            *items[i].buffer = std::move(buffers[i]);
        }
    });
}

extern "C" const char* can_adam_foreach(
    const AdamItem* items, std::size_t count, double lr, double beta1,
    double beta2, double eps, double decay, bool decoupled, bool amsgrad,
    bool maximize
) noexcept {
    return run([&] {
        std::vector<Tensor> params, grads, means, variances, maxima;
        std::vector<at::Scalar> step_sizes, correction2;
        params.reserve(count);
        grads.reserve(count);
        means.reserve(count);
        variances.reserve(count);
        maxima.reserve(count);
        step_sizes.reserve(count);
        correction2.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& item = items[i];
            params.push_back(*item.param);
            grads.push_back(*item.grad);
            means.push_back(*item.mean);
            variances.push_back(*item.variance);
            if (amsgrad) {
                maxima.push_back(*item.maximum);
            }
            step_sizes.emplace_back(-lr / (1 - std::pow(beta1, item.step)));
            correction2.emplace_back(std::sqrt(1 - std::pow(beta2, item.step)));
        }
        if (maximize) {
            grads = at::_foreach_neg(grads);
        }
        if (decay != 0) {
            if (decoupled) {
                at::_foreach_mul_(params, 1 - lr * decay);
            } else {
                grads = at::_foreach_add(grads, params, decay);
            }
        }
        at::_foreach_lerp_(means, grads, 1 - beta1);
        at::_foreach_mul_(variances, beta2);
        at::_foreach_addcmul_(variances, grads, grads, 1 - beta2);
        if (amsgrad) {
            at::_foreach_maximum_(maxima, variances);
        }
        auto denom = at::_foreach_sqrt(amsgrad ? maxima : variances);
        at::_foreach_div_(denom, correction2);
        at::_foreach_add_(denom, eps);
        at::_foreach_addcdiv_(params, means, denom, step_sizes);
    });
}

enum class BinaryOp : std::uint8_t { Add, Mul, Div };

extern "C" const char* can_tensor_foreach_binary(
    BinaryOp op, const Tensor* const* lhs, const Tensor* const* rhs,
    Tensor* const* output, std::size_t count, double scalar
) noexcept {
    return run([&] {
        std::vector<Tensor> left, right, result;
        left.reserve(count);
        if (rhs != nullptr) {
            right.reserve(count);
        }
        for (std::size_t i = 0; i < count; ++i) {
            left.push_back(*lhs[i]);
            if (rhs != nullptr) {
                right.push_back(*rhs[i]);
            }
        }
        switch (op) {
            case BinaryOp::Add:
                if (output != nullptr) {
                    result = rhs ? at::_foreach_add(left, right, scalar)
                                 : at::_foreach_add(left, scalar);
                } else if (rhs) {
                    at::_foreach_add_(left, right, scalar);
                } else {
                    at::_foreach_add_(left, scalar);
                }
                break;
            case BinaryOp::Mul:
                if (output != nullptr) {
                    result = rhs ? at::_foreach_mul(left, right)
                                 : at::_foreach_mul(left, scalar);
                } else if (rhs) {
                    at::_foreach_mul_(left, right);
                } else {
                    at::_foreach_mul_(left, scalar);
                }
                break;
            case BinaryOp::Div:
                if (output != nullptr) {
                    result = rhs ? at::_foreach_div(left, right)
                                 : at::_foreach_div(left, scalar);
                } else if (rhs) {
                    at::_foreach_div_(left, right);
                } else {
                    at::_foreach_div_(left, scalar);
                }
                break;
        }
        for (std::size_t i = 0; i < result.size(); ++i) {
            *output[i] = std::move(result[i]);
        }
    });
}
