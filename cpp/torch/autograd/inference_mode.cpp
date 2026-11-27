#include <c10/core/InferenceMode.h>

#include "../error.h"

extern "C" bool trainkit_inference_mode_enabled() noexcept {
    return c10::InferenceMode::is_enabled();
}

extern "C" const char* trainkit_inference_mode_enter(
    bool enabled, c10::InferenceMode** guard) noexcept {
    return trainkit::torch::run([&] { *guard = new c10::InferenceMode(enabled); });
}

extern "C" void trainkit_inference_mode_exit(c10::InferenceMode* guard) noexcept {
    delete guard;
}
