#pragma once

#include <cstdio>
#include <exception>

namespace trainkit::foreach {
inline thread_local char error[2048];

template <typename F>
const char* run(F update) noexcept {
    try {
        update();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown ATen exception");
    }
    return error;
}
}
