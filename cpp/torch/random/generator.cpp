#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <cstdint>
#include <limits>
#include <mutex>

#include "../error.h"

namespace {
at::Device generator_device(int32_t ordinal) {
    if (ordinal == -1) {
        return at::Device(at::kCPU);
    }
    TORCH_CHECK(ordinal >= 0 && ordinal <= std::numeric_limits<c10::DeviceIndex>::max(),
                "invalid CUDA device ordinal: ", ordinal);
    return at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(ordinal));
}
}

extern "C" const char* trainkit_generator_new(
    int32_t ordinal, bool use_default, uint64_t seed, at::Generator** out) noexcept {
    return trainkit::torch::run([&] {
        const auto device = generator_device(ordinal);
        auto& ctx = at::globalContext();
        if (use_default) {
            *out = new at::Generator(ctx.defaultGenerator(device));
            return;
        }

        auto generator = [&] {
            if (device.is_cpu()) {
                return at::detail::createCPUGenerator(seed);
            }
            ctx.lazyInitDevice(device.type());
            auto cuda = ctx.getAcceleratorHooksInterface(device.type()).getNewGenerator(device.index());
            cuda.set_current_seed(seed);
            return cuda;
        }();
        *out = new at::Generator(std::move(generator));
    });
}

extern "C" void trainkit_generator_drop(at::Generator* generator) noexcept {
    delete generator;
}

extern "C" const char* trainkit_generator_seed(
    at::Generator& generator, uint64_t seed) noexcept {
    return trainkit::torch::run([&] {
        std::scoped_lock lock(generator.mutex());
        generator.set_current_seed(seed);
    });
}

extern "C" const char* trainkit_generator_get_state(
    at::Generator& generator, at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        std::scoped_lock lock(generator.mutex());
        out = generator.get_state();
    });
}

extern "C" const char* trainkit_generator_set_state(
    at::Generator& generator, const at::Tensor& state) noexcept {
    return trainkit::torch::run([&] {
        std::scoped_lock lock(generator.mutex());
        // CPU state uses native POD fields. Copy to aligned storage even
        // when checkpoint bytes are stored at an offset in a larger tensor.
        generator.set_state(state.clone());
    });
}

extern "C" const char* trainkit_generator_fill(
    const at::Generator& generator, at::Tensor& tensor, bool normal, double a, double b) noexcept {
    return trainkit::torch::run([&] {
        TORCH_CHECK(tensor.device() == generator.device(), "generator and tensor devices must match");
        // ATen's sampling kernels take the generator lock internally.
        if (normal) {
            tensor.normal_(a, b, generator);
        } else {
            tensor.uniform_(a, b, generator);
        }
    });
}

extern "C" const char* trainkit_generator_random(
    const at::Generator& generator, at::Tensor& tensor, int64_t low, int64_t high) noexcept {
    return trainkit::torch::run([&] {
        TORCH_CHECK(tensor.device() == generator.device(), "generator and tensor devices must match");
        tensor.random_(low, high, generator);
    });
}
