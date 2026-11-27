#include <ATen/ops/celu.h>
#include <ATen/ops/elu.h>
#include <ATen/ops/hardtanh.h>
#include <ATen/ops/leaky_relu.h>
#include <ATen/ops/softplus.h>
#include <cstdint>

#include "../../error.h"

extern "C" const char* trainkit_configured_activation(
    uint8_t op, const at::Tensor& input, double first, double second, at::Tensor& output) noexcept {
    return trainkit::torch::run([&] {
        switch (op) {
            case 0: output = at::leaky_relu(input, first); break;
            case 1: output = at::elu(input, first); break;
            case 2: output = at::celu(input, first); break;
            case 3: output = at::softplus(input, first, second); break;
            case 4: output = at::hardtanh(input, first, second); break;
            default: TORCH_CHECK(false, "unknown activation");
        }
    });
}
