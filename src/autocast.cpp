#include <ATen/autocast_mode.h>
#include <cstdint>

namespace amp = at::autocast;

namespace {
constexpr at::DeviceType devices[] = {at::kCPU, at::kCUDA, at::kMPS};
constexpr at::ScalarType dtypes[] = {at::kHalf, at::kBFloat16};
}

extern "C" bool can_autocast_enter(
    std::uint8_t device, std::uint8_t dtype, bool enabled,
    std::int32_t* previous_dtype, bool* previously_enabled
) {
    const auto device_type = devices[device];
    if (!amp::is_autocast_available(device_type)) {
        return false;
    }

    *previous_dtype = static_cast<std::int32_t>(amp::get_autocast_dtype(device_type));
    *previously_enabled = amp::is_autocast_enabled(device_type);
    amp::set_autocast_dtype(device_type, dtypes[dtype]);
    amp::set_autocast_enabled(device_type, enabled);
    amp::increment_nesting();
    return true;
}

extern "C" void can_autocast_exit(
    std::uint8_t device, std::int32_t previous_dtype, bool previously_enabled
) {
    if (amp::decrement_nesting() == 0) {
        amp::clear_cache();
    }
    const auto device_type = devices[device];
    amp::set_autocast_enabled(device_type, previously_enabled);
    amp::set_autocast_dtype(device_type, static_cast<at::ScalarType>(previous_dtype));
}
