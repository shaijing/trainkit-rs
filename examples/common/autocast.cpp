#include <ATen/autocast_mode.h>
#include <cstdint>

namespace amp = at::autocast;

extern "C" bool can_cuda_bf16_autocast_enter(std::int32_t* previous_dtype) {
    *previous_dtype = static_cast<std::int32_t>(amp::get_autocast_dtype(at::kCUDA));
    const bool previously_enabled = amp::is_autocast_enabled(at::kCUDA);
    amp::set_autocast_dtype(at::kCUDA, at::kBFloat16);
    amp::set_autocast_enabled(at::kCUDA, true);
    amp::increment_nesting();
    return previously_enabled;
}

extern "C" void can_cuda_bf16_autocast_exit(
    std::int32_t previous_dtype, bool previously_enabled
) {
    if (amp::decrement_nesting() == 0) {
        amp::clear_cache();
    }
    amp::set_autocast_enabled(at::kCUDA, previously_enabled);
    amp::set_autocast_dtype(at::kCUDA, static_cast<at::ScalarType>(previous_dtype));
}
