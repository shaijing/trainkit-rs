#include <ATen/ops/_foreach_abs.h>
#include <ATen/ops/_foreach_acos.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_addcdiv.h>
#include <ATen/ops/_foreach_addcmul.h>
#include <ATen/ops/_foreach_asin.h>
#include <ATen/ops/_foreach_atan.h>
#include <ATen/ops/_foreach_ceil.h>
#include <ATen/ops/_foreach_clamp_max.h>
#include <ATen/ops/_foreach_clamp_min.h>
#include <ATen/ops/_foreach_clone.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_cos.h>
#include <ATen/ops/_foreach_cosh.h>
#include <ATen/ops/_foreach_div.h>
#include <ATen/ops/_foreach_erf.h>
#include <ATen/ops/_foreach_erfc.h>
#include <ATen/ops/_foreach_exp.h>
#include <ATen/ops/_foreach_expm1.h>
#include <ATen/ops/_foreach_floor.h>
#include <ATen/ops/_foreach_frac.h>
#include <ATen/ops/_foreach_lerp.h>
#include <ATen/ops/_foreach_lgamma.h>
#include <ATen/ops/_foreach_log.h>
#include <ATen/ops/_foreach_log10.h>
#include <ATen/ops/_foreach_log1p.h>
#include <ATen/ops/_foreach_log2.h>
#include <ATen/ops/_foreach_max.h>
#include <ATen/ops/_foreach_maximum.h>
#include <ATen/ops/_foreach_minimum.h>
#include <ATen/ops/_foreach_mm.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_neg.h>
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_foreach_pow.h>
#include <ATen/ops/_foreach_powsum.h>
#include <ATen/ops/_foreach_reciprocal.h>
#include <ATen/ops/_foreach_round.h>
#include <ATen/ops/_foreach_rsqrt.h>
#include <ATen/ops/_foreach_sigmoid.h>
#include <ATen/ops/_foreach_sign.h>
#include <ATen/ops/_foreach_sin.h>
#include <ATen/ops/_foreach_sinh.h>
#include <ATen/ops/_foreach_sqrt.h>
#include <ATen/ops/_foreach_sub.h>
#include <ATen/ops/_foreach_tan.h>
#include <ATen/ops/_foreach_tanh.h>
#include <ATen/ops/_foreach_trunc.h>
#include <ATen/ops/_foreach_zero.h>
#include <ATen/core/Tensor.h>
#include <bit>
#include <cstdint>
#include <vector>
#include "../error.h"

namespace {
using at::Tensor;
using trainkit::torch::run;

// Keep this in sync with Op in bridge.rs.
enum class Op : std::uint8_t {
    Neg = 0,
    Sqrt = 1,
    Rsqrt = 2,
    Reciprocal = 3,
    Abs = 4,
    Sign = 5,
    Ceil = 6,
    Floor = 7,
    Round = 8,
    Trunc = 9,
    Frac = 10,
    Exp = 11,
    Expm1 = 12,
    Log = 13,
    Log1p = 14,
    Log2 = 15,
    Log10 = 16,
    Sin = 17,
    Cos = 18,
    Tan = 19,
    Asin = 20,
    Acos = 21,
    Atan = 22,
    Sinh = 23,
    Cosh = 24,
    Tanh = 25,
    Sigmoid = 26,
    Erf = 27,
    Erfc = 28,
    Lgamma = 29,
    Zero = 30,
    Add = 31,
    Sub = 32,
    Mul = 33,
    Div = 34,
    Pow = 35,
    Maximum = 36,
    Minimum = 37,
    ClampMin = 38,
    ClampMax = 39,
    Lerp = 40,
    Addcmul = 41,
    Addcdiv = 42,
    PowBase = 43,
    Norm = 44,
    Max = 45,
    Powsum = 46,
    Mm = 47,
    Clone = 48,
    Copy = 49,
};

// Keep the layout and tags in sync with ScalarValue in bridge.rs.
struct ScalarValue {
    std::uint64_t bits;
    double imag;
    std::uint8_t kind;

    at::Scalar decode() const {
        switch (kind) {
            case 0: return std::bit_cast<std::int64_t>(bits);
            case 1: return bits;
            case 2: return std::bit_cast<double>(bits);
            case 3: return bits != 0;
            case 4: return c10::complex<double>{std::bit_cast<double>(bits), imag};
        }
        TORCH_CHECK(false, "invalid foreach scalar tag");
    }
};

struct Request {
    const Tensor* const* lhs;
    const Tensor* const* rhs;
    const Tensor* const* third;
    const Tensor* tensor;
    const ScalarValue* scalars;
    Tensor* const* output;
    std::size_t count;
    ScalarValue scalar;
    std::int32_t option;
    bool write_output;
};

std::vector<Tensor> tensors(const Tensor* const* input, std::size_t count) {
    std::vector<Tensor> list;
    if (input != nullptr) {
        list.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            list.push_back(*input[i]);
        }
    }
    return list;
}

template <typename T>
std::optional<T> optional_enum(std::int32_t value) {
    return value < 0 ? std::nullopt : std::optional{static_cast<T>(value)};
}

#define FOREACH_FUNCTIONAL(name, ...)                                               \
    do {                                                                            \
        if (request.write_output) {                                                 \
            at::_foreach_##name##_out(output, __VA_ARGS__);                          \
        } else {                                                                    \
            result = at::_foreach_##name(__VA_ARGS__);                               \
        }                                                                           \
    } while (false)

#define FOREACH_CALL(name, ...)                                                     \
    do {                                                                            \
        if (request.output) {                                                       \
            FOREACH_FUNCTIONAL(name, __VA_ARGS__);                                  \
        } else {                                                                    \
            at::_foreach_##name##_(__VA_ARGS__);                                     \
        }                                                                           \
    } while (false)

#define UNARY(op, name)                                                              \
    case Op::op: FOREACH_CALL(name, lhs); break

#define BINARY(op, name)                                                             \
    case Op::op:                                                                     \
        if (request.rhs) { FOREACH_CALL(name, lhs, rhs); }                           \
        else if (request.scalars) { FOREACH_CALL(name, lhs, scalars); }              \
        else { FOREACH_CALL(name, lhs, scalar); }                            \
        break

#define BINARY_TENSOR(op, name)                                                      \
    case Op::op:                                                                     \
        if (request.tensor) { FOREACH_CALL(name, lhs, *request.tensor); }            \
        else if (request.rhs) { FOREACH_CALL(name, lhs, rhs); }                      \
        else if (request.scalars) { FOREACH_CALL(name, lhs, scalars); }              \
        else { FOREACH_CALL(name, lhs, scalar); }                            \
        break

#define ADD_PRODUCT(op, name)                                                        \
    case Op::op:                                                                     \
        if (request.tensor) { FOREACH_CALL(name, lhs, rhs, third, *request.tensor); }\
        else if (request.scalars) { FOREACH_CALL(name, lhs, rhs, third, scalars); }  \
        else { FOREACH_CALL(name, lhs, rhs, third, scalar); }                \
        break
}

extern "C" const char* can_tensor_foreach(Op op, const Request& request) noexcept {
    return run([&] {
        auto lhs = tensors(request.lhs, request.count);
        auto rhs = tensors(request.rhs, request.count);
        auto third = tensors(request.third, request.count);
        std::vector<at::Scalar> scalars;
        if (request.scalars) {
            scalars.reserve(request.count);
            for (std::size_t i = 0; i < request.count; ++i) {
                scalars.push_back(request.scalars[i].decode());
            }
        }
        const auto scalar = request.scalar.decode();
        auto output = tensors(request.write_output ? request.output : nullptr, request.count);
        std::vector<Tensor> result;
        switch (op) {
            UNARY(Neg, neg);
            UNARY(Sqrt, sqrt);
            UNARY(Rsqrt, rsqrt);
            UNARY(Reciprocal, reciprocal);
            UNARY(Abs, abs);
            UNARY(Sign, sign);
            UNARY(Ceil, ceil);
            UNARY(Floor, floor);
            UNARY(Round, round);
            UNARY(Trunc, trunc);
            UNARY(Frac, frac);
            UNARY(Exp, exp);
            UNARY(Expm1, expm1);
            UNARY(Log, log);
            UNARY(Log1p, log1p);
            UNARY(Log2, log2);
            UNARY(Log10, log10);
            UNARY(Sin, sin);
            UNARY(Cos, cos);
            UNARY(Tan, tan);
            UNARY(Asin, asin);
            UNARY(Acos, acos);
            UNARY(Atan, atan);
            UNARY(Sinh, sinh);
            UNARY(Cosh, cosh);
            UNARY(Tanh, tanh);
            UNARY(Sigmoid, sigmoid);
            UNARY(Erf, erf);
            UNARY(Erfc, erfc);
            UNARY(Lgamma, lgamma);
            UNARY(Zero, zero);

            case Op::Add:
                if (request.tensor) { FOREACH_CALL(add, lhs, *request.tensor, scalar); }
                else if (request.rhs) { FOREACH_CALL(add, lhs, rhs, scalar); }
                else if (request.scalars) { FOREACH_CALL(add, lhs, scalars); }
                else { FOREACH_CALL(add, lhs, scalar); }
                break;
            case Op::Sub:
                if (request.rhs) { FOREACH_CALL(sub, lhs, rhs, scalar); }
                else if (request.scalars) { FOREACH_CALL(sub, lhs, scalars); }
                else { FOREACH_CALL(sub, lhs, scalar); }
                break;
            BINARY_TENSOR(Mul, mul);
            BINARY_TENSOR(Div, div);
            BINARY(Pow, pow);
            BINARY(Maximum, maximum);
            BINARY(Minimum, minimum);
            BINARY(ClampMin, clamp_min);
            BINARY(ClampMax, clamp_max);
            case Op::Lerp:
                if (request.third) { FOREACH_CALL(lerp, lhs, rhs, third); }
                else if (request.scalars) { FOREACH_CALL(lerp, lhs, rhs, scalars); }
                else { FOREACH_CALL(lerp, lhs, rhs, scalar); }
                break;
            ADD_PRODUCT(Addcmul, addcmul);
            ADD_PRODUCT(Addcdiv, addcdiv);
            case Op::PowBase: result = at::_foreach_pow(scalar, lhs); break;
            case Op::Norm:
                FOREACH_FUNCTIONAL(norm, lhs, scalar, optional_enum<at::ScalarType>(request.option));
                break;
            case Op::Max: FOREACH_FUNCTIONAL(max, lhs); break;
            case Op::Powsum:
                FOREACH_FUNCTIONAL(powsum, lhs, scalar, optional_enum<at::ScalarType>(request.option));
                break;
            case Op::Mm: result = at::_foreach_mm(lhs, rhs); break;
            case Op::Clone:
                FOREACH_FUNCTIONAL(clone, lhs, optional_enum<at::MemoryFormat>(request.option));
                break;
            case Op::Copy: FOREACH_CALL(copy, lhs, rhs, scalar.toBool()); break;
        }
        for (std::size_t i = 0; i < result.size(); ++i) {
            *request.output[i] = std::move(result[i]);
        }
    });
}
