#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/rand.h>
#include <ATen/ops/rand_like.h>
#include <ATen/ops/randint.h>
#include <ATen/ops/randn.h>
#include <ATen/ops/randn_like.h>
#include <ATen/ops/randperm.h>
#include <cstddef>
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

void check_device(const at::Generator& generator, const at::Tensor& tensor) {
    TORCH_CHECK(tensor.defined() && tensor.device() == generator.device(),
                "generator and tensor devices must match");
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
        check_device(generator, tensor);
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
        check_device(generator, tensor);
        tensor.random_(low, high, generator);
    });
}

extern "C" const char* trainkit_generator_randperm(
    const at::Generator& generator, int64_t n, bool write_out, at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        if (write_out) {
            check_device(generator, out);
            at::randperm_out(out, n, generator);
        } else {
            out = at::randperm(n, generator, at::TensorOptions().dtype(at::kLong).device(generator.device()));
        }
    });
}

extern "C" const char* trainkit_generator_like(
    const at::Generator& generator, const at::Tensor& input, bool normal, bool write_out,
    at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        if (write_out) {
            check_device(generator, out);
            if (normal) {
                at::randn_like_out(out, input, generator);
            } else {
                at::rand_like_out(out, input, generator);
            }
        } else {
            check_device(generator, input);
            out = normal ? at::randn_like(input, generator) : at::rand_like(input, generator);
        }
    });
}

extern "C" const char* trainkit_generator_float_out(
    const at::Generator& generator, const int64_t* dims, std::size_t count,
    bool normal, at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        check_device(generator, out);
        const at::IntArrayRef shape(dims, count);
        if (normal) {
            at::randn_out(out, shape, generator);
        } else {
            at::rand_out(out, shape, generator);
        }
    });
}

extern "C" const char* trainkit_generator_randint_out(
    const at::Generator& generator, const int64_t* dims, std::size_t count,
    bool has_low, int64_t low, int64_t high, at::Tensor& out) noexcept {
    return trainkit::torch::run([&] {
        check_device(generator, out);
        const at::IntArrayRef shape(dims, count);
        if (has_low) {
            at::randint_out(out, low, high, shape, generator);
        } else {
            at::randint_out(out, high, shape, generator);
        }
    });
}
