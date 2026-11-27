#pragma once

#include <c10/core/impl/VirtualGuardImpl.h>

namespace trainkit::torch::cuda {
inline c10::Stream current_stream(c10::Device device) {
    return c10::impl::VirtualGuardImpl(c10::DeviceType::CUDA).getStream(device);
}
}
