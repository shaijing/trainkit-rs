#include <ATen/Context.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "../error.h"

namespace {
using at::Float32MatmulPrecision;
using at::SDPBackend;
using trainkit::torch::run;

constexpr std::array backends{
    SDPBackend::math, SDPBackend::flash_attention, SDPBackend::efficient_attention,
    SDPBackend::cudnn_attention, SDPBackend::overrideable,
};
static_assert(backends.size() == at::num_sdp_backends);

struct SdpSwitch {
    bool (at::Context::*get)() const;
    void (at::Context::*set)(bool);
};

constexpr std::array switches{
    SdpSwitch{&at::Context::userEnabledMathSDP, &at::Context::setSDPUseMath},
    SdpSwitch{&at::Context::userEnabledFlashSDP, &at::Context::setSDPUseFlash},
    SdpSwitch{&at::Context::userEnabledMemEfficientSDP, &at::Context::setSDPUseMemEfficient},
    SdpSwitch{&at::Context::userEnabledCuDNNSDP, &at::Context::setSDPUseCuDNN},
    SdpSwitch{&at::Context::userEnabledOverrideableSDP, &at::Context::setSDPUseOverrideable},
};
static_assert(switches.size() == backends.size());
}

extern "C" uint8_t trainkit_deterministic_algorithms() noexcept {
    auto& ctx = at::globalContext();
    if (!ctx.deterministicAlgorithms()) {
        return 0;
    }
    return ctx.deterministicAlgorithmsWarnOnly() ? 1 : 2;
}

extern "C" void trainkit_set_deterministic_algorithms(uint8_t mode) noexcept {
    at::globalContext().setDeterministicAlgorithms(mode != 0, mode == 1);
}

extern "C" uint8_t trainkit_float32_matmul_precision() noexcept {
    switch (at::globalContext().float32MatmulPrecision()) {
        case Float32MatmulPrecision::HIGHEST: return 0;
        case Float32MatmulPrecision::HIGH: return 1;
        case Float32MatmulPrecision::MEDIUM: return 2;
    }
    return 255;
}

extern "C" const char* trainkit_set_float32_matmul_precision(uint8_t precision) noexcept {
    return run([&] {
        constexpr std::array names{"highest", "high", "medium"};
        at::globalContext().setFloat32MatmulPrecision(names.at(precision));
    });
}

extern "C" bool trainkit_sdp_backend_enabled(uint8_t backend) noexcept {
    return (at::globalContext().*switches[backend].get)();
}

extern "C" void trainkit_set_sdp_backend_enabled(uint8_t backend, bool enabled) noexcept {
    (at::globalContext().*switches[backend].set)(enabled);
}

extern "C" bool trainkit_sdp_fa3_enabled() noexcept {
    return at::globalContext().userEnabledFA3SDP();
}

extern "C" void trainkit_set_sdp_fa3_enabled(bool enabled) noexcept {
    at::globalContext().setSDPUseFA3(enabled);
}

extern "C" const char* trainkit_sdp_priority(uint8_t* out) noexcept {
    return run([&] {
        const auto order = at::globalContext().sDPPriorityOrder();
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto backend = std::find(backends.begin(), backends.end(), order[i]);
            TORCH_CHECK(backend != backends.end(), "unknown SDPA backend in priority order");
            out[i] = static_cast<uint8_t>(backend - backends.begin());
        }
    });
}

extern "C" const char* trainkit_set_sdp_priority(const uint8_t* order) noexcept {
    return run([&] {
        std::vector<int64_t> native;
        native.reserve(backends.size());
        for (std::size_t i = 0; i < backends.size(); ++i) {
            native.push_back(static_cast<int64_t>(backends.at(order[i])));
        }
        at::globalContext().setSDPPriorityOrder(native);
    });
}
