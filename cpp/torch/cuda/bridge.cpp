#include <ATen/core/Tensor.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <cstdint>

#include "../error.h"
#include "stream.h"

using trainkit::torch::run;

namespace {
struct Stream {
    int64_t id;
    int32_t device;

    c10::Stream unpack() const {
        return c10::Stream::unpack3(id, static_cast<c10::DeviceIndex>(device), c10::DeviceType::CUDA);
    }
};

void pack(c10::Stream stream, Stream* out) {
    *out = {stream.id(), stream.device_index()};
}

c10::Device checked_device(int32_t ordinal, const c10::impl::VirtualGuardImpl& cuda) {
    TORCH_CHECK(ordinal >= 0 && ordinal < cuda.deviceCount(), "invalid CUDA device ordinal: ", ordinal);
    return c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(ordinal));
}
}

extern "C" const char* trainkit_cuda_stream_current(int32_t ordinal, Stream* out) noexcept {
    return run([&] {
        c10::impl::VirtualGuardImpl cuda(c10::DeviceType::CUDA);
        pack(trainkit::torch::cuda::current_stream(checked_device(ordinal, cuda)), out);
    });
}

extern "C" const char* trainkit_cuda_stream_default(int32_t ordinal, Stream* out) noexcept {
    return run([&] {
        c10::impl::VirtualGuardImpl cuda(c10::DeviceType::CUDA);
        pack(cuda.getDefaultStream(checked_device(ordinal, cuda)), out);
    });
}

extern "C" const char* trainkit_cuda_stream_pooled(int32_t ordinal, bool high_priority, Stream* out) noexcept {
    return run([&] {
        c10::impl::VirtualGuardImpl cuda(c10::DeviceType::CUDA);
        pack(cuda.getStreamFromGlobalPool(checked_device(ordinal, cuda), high_priority), out);
    });
}

extern "C" const char* trainkit_cuda_stream_enter(const Stream* stream, c10::StreamGuard** out) noexcept {
    return run([&] { *out = new c10::StreamGuard(stream->unpack()); });
}

extern "C" void trainkit_cuda_stream_exit(c10::StreamGuard* guard) noexcept {
    delete guard;
}

extern "C" const char* trainkit_cuda_stream_raw(const Stream* stream, void** out) noexcept {
    return run([&] { *out = stream->unpack().native_handle(); });
}

extern "C" const char* trainkit_cuda_stream_query(const Stream* stream, bool* out) noexcept {
    return run([&] { *out = stream->unpack().query(); });
}

extern "C" const char* trainkit_cuda_stream_sync(const Stream* stream) noexcept {
    return run([&] { stream->unpack().synchronize(); });
}

extern "C" const char* trainkit_cuda_stream_record_tensor(
    const Stream* stream, const at::Tensor* tensor) noexcept {
    return run([&] {
        auto native_stream = stream->unpack();
        TORCH_CHECK(tensor->defined() && tensor->device() == native_stream.device(),
                    "record_stream requires a Tensor on the stream's CUDA device");
        tensor->record_stream(native_stream);
    });
}

extern "C" const char* trainkit_cuda_event_new(bool timing, c10::Event** out) noexcept {
    return run([&] {
        *out = new c10::Event(c10::DeviceType::CUDA,
                              timing ? c10::EventFlag::BACKEND_DEFAULT : c10::EventFlag::PYTORCH_DEFAULT);
    });
}

extern "C" void trainkit_cuda_event_drop(c10::Event* event) noexcept {
    delete event;
}

extern "C" const char* trainkit_cuda_event_record(c10::Event* event, const Stream* stream) noexcept {
    return run([&] { event->record(stream->unpack()); });
}

extern "C" const char* trainkit_cuda_event_wait(const c10::Event* event, const Stream* stream) noexcept {
    return run([&] { event->block(stream->unpack()); });
}

extern "C" const char* trainkit_cuda_event_query(const c10::Event* event, bool* out) noexcept {
    return run([&] { *out = event->query(); });
}

extern "C" const char* trainkit_cuda_event_sync(const c10::Event* event) noexcept {
    return run([&] { event->synchronize(); });
}

extern "C" const char* trainkit_cuda_event_elapsed(
    const c10::Event* start, const c10::Event* end, double* out) noexcept {
    return run([&] {
        TORCH_CHECK(start->flag() == c10::EventFlag::BACKEND_DEFAULT &&
                    end->flag() == c10::EventFlag::BACKEND_DEFAULT, "both CUDA events must enable timing");
        TORCH_CHECK(start->device_index() == end->device_index(), "CUDA events must be on the same device");
        *out = start->elapsedTime(*end);
    });
}
