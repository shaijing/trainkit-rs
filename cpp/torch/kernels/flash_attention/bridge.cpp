#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <dlfcn.h>
#include <torch/csrc/autograd/custom_function.h>

#include "../../foreach/error.h"

namespace {
struct IntSlice {
    const int32_t* data;
    size_t size;
};

struct Options {
    int64_t max_query_len;
    int64_t max_key_len;
    int64_t window_left;
    int64_t window_right;
    int64_t chunk;
    float scale;
    float softcap;
    uint32_t splits;
    uint32_t sm_margin;
    bool has_scale;
    bool causal;
    bool deterministic;
    IntSlice cu_seqlens_q;
    IntSlice cu_seqlens_k;
    IntSlice seqused_q;
    IntSlice seqused_k;
    IntSlice leftpad_k;
};

extern "C" const char* trainkit_flash_forward_impl(
    const at::Tensor*, const at::Tensor*, const at::Tensor*, at::Tensor*, at::Tensor*,
    const Options*, void*, bool, void**);
extern "C" const char* trainkit_flash_backward_impl(
    const void*, const at::Tensor*, const at::Tensor*, const at::Tensor*,
    const at::Tensor*, const at::Tensor*, const at::Tensor*, at::Tensor*,
    at::Tensor*, at::Tensor*, void*);
extern "C" void trainkit_flash_drop_plan(void*);

void check(const char* error) {
    TORCH_CHECK(error == nullptr, error == nullptr ? "" : error);
}

void* current_stream(at::Device device) {
    TORCH_CHECK(device.is_cuda(), "FlashAttention requires CUDA tensors");
    using GetStream = int (*)(int32_t, void**);
    static auto get_stream = reinterpret_cast<GetStream>(
        dlsym(RTLD_DEFAULT, "aoti_torch_get_current_cuda_stream"));
    TORCH_CHECK(get_stream, "LibTorch CUDA current-stream API is unavailable");
    void* stream = nullptr;
    TORCH_CHECK(get_stream(device.index(), &stream) == 0, "could not get PyTorch CUDA stream");
    return stream;
}

struct SavedPlan final : torch::CustomClassHolder {
    void* handle = nullptr;
    ~SavedPlan() override {
        if (handle != nullptr) {
            trainkit_flash_drop_plan(handle);
        }
    }
};

class FlashAttention : public torch::autograd::Function<FlashAttention> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, Options options, bool save) {
        TORCH_CHECK(q.dim() == 3 || q.dim() == 4, "Q must be THD or BSHD");
        c10::DeviceGuard guard(q.device());
        auto stream = current_stream(q.device());
        auto out = at::empty(q.sizes(), q.options());
        auto lse_options = q.options().dtype(at::kFloat);
        auto lse = q.dim() == 4
            ? at::empty({q.size(0), q.size(2), q.size(1)}, lse_options)
            : at::empty({q.size(1), q.size(0)}, lse_options);
        auto plan = c10::make_intrusive<SavedPlan>();
        check(trainkit_flash_forward_impl(&q, &k, &v, &out, &lse, &options,
                                           stream, save, &plan->handle));
        if (save) {
            ctx->save_for_backward({q, k, v, out, lse});
            ctx->saved_data["plan"] = c10::IValue::make_capsule(std::move(plan));
        }
        ctx->mark_non_differentiable({lse});
        ctx->set_materialize_grads(false);
        return {out, lse};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx, torch::autograd::variable_list gradients) {
        if (!gradients[0].defined()) {
            return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
        }
        const auto saved = ctx->get_saved_variables();
        const auto& q = saved[0];
        const auto& k = saved[1];
        const auto& v = saved[2];
        const auto& o = saved[3];
        const auto& lse = saved[4];
        c10::DeviceGuard guard(q.device());
        auto stream = current_stream(q.device());
        auto d_o = gradients[0].contiguous();
        auto d_q = at::empty(q.sizes(), q.options());
        auto d_k = at::empty(k.sizes(), k.options());
        auto d_v = at::empty(v.sizes(), v.options());
        const auto plan = ctx->saved_data.at("plan").toCapsule();
        auto* state = static_cast<const SavedPlan*>(plan.get());
        check(trainkit_flash_backward_impl(state->handle, &q, &k, &v, &o, &d_o, &lse,
                                            &d_q, &d_k, &d_v, stream));
        return {d_q, d_k, d_v, at::Tensor(), at::Tensor()};
    }
};
}

extern "C" const char* trainkit_flash_autograd(
    const at::Tensor* q, const at::Tensor* k, const at::Tensor* v, const Options* options,
    at::Tensor* out, at::Tensor* lse) noexcept {
    return trainkit::foreach::run([&] {
        const bool save = at::GradMode::is_enabled()
            && (q->requires_grad() || k->requires_grad() || v->requires_grad());
        auto output = FlashAttention::apply(*q, *k, *v, *options, save);
        *out = std::move(output[0]);
        *lse = std::move(output[1]);
    });
}

extern "C" const char* trainkit_flash_current_stream(
    int32_t device, void** stream) noexcept {
    return trainkit::foreach::run([&] {
        *stream = current_stream(at::Device(at::kCUDA, device));
    });
}

extern "C" const char* trainkit_flash_cuda_guard(
    int32_t device, void** guard) noexcept {
    return trainkit::foreach::run([&] {
        *guard = new c10::DeviceGuard(at::Device(at::kCUDA, device));
    });
}

extern "C" void trainkit_flash_cuda_unguard(void* guard) noexcept {
    delete static_cast<c10::DeviceGuard*>(guard);
}

extern "C" const char* trainkit_flash_bump_versions(
    const at::Tensor* key, const at::Tensor* value) noexcept {
    return trainkit::foreach::run([&] {
        key->unsafeGetTensorImpl()->bump_version();
        value->unsafeGetTensorImpl()->bump_version();
    });
}

// Used by the CUDA integration example to exercise a non-default torch stream.
extern "C" const char* trainkit_flash_test_stream_enter(
    int32_t device, void** guard) noexcept {
    return trainkit::foreach::run([&] {
        c10::impl::VirtualGuardImpl cuda(at::kCUDA);
        auto stream = cuda.getStreamFromGlobalPool(at::Device(at::kCUDA, device));
        *guard = new c10::StreamGuard(stream);
    });
}

extern "C" void trainkit_flash_test_stream_exit(void* guard) noexcept {
    delete static_cast<c10::StreamGuard*>(guard);
}
