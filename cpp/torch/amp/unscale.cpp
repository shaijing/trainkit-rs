#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <cstddef>
#include <vector>
#include "../error.h"

extern "C" const char* can_amp_foreach_non_finite_check_and_unscale(
    at::Tensor* const* gradients,
    std::size_t count,
    at::Tensor& found_inf,
    const at::Tensor& inv_scale
) noexcept {
    return trainkit::torch::run([&] {
        std::vector<at::Tensor> list;
        list.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            list.push_back(*gradients[i]);
        }
        at::_amp_foreach_non_finite_check_and_unscale_(list, found_inf, inv_scale);
    });
}
