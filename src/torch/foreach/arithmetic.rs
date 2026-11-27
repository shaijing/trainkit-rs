//! Arithmetic and elementary math.
//!
//! The `addcmul_tensor` and `addcdiv_tensor` variants take packed coefficients
//! in a contiguous 1-D CPU tensor, including when the input lists are on CUDA.
//! In `add_tensor`, `mul_tensor` and `div_tensor`, the operand is instead a
//! single scalar tensor.

use super::bridge::{Args, Op, inplace, out, out_into};
use super::{Result, Scalar, Tensor};
unary!(neg, neg_, neg_out, Neg);
unary!(sqrt, sqrt_, sqrt_out, Sqrt);
unary!(rsqrt, rsqrt_, rsqrt_out, Rsqrt);
unary!(reciprocal, reciprocal_, reciprocal_out, Reciprocal);
unary!(abs, abs_, abs_out, Abs);
unary!(sign, sign_, sign_out, Sign);
unary!(ceil, ceil_, ceil_out, Ceil);
unary!(floor, floor_, floor_out, Floor);
unary!(round, round_, round_out, Round);
unary!(trunc, trunc_, trunc_out, Trunc);
unary!(frac, frac_, frac_out, Frac);
unary!(exp, exp_, exp_out, Exp);
unary!(expm1, expm1_, expm1_out, Expm1);
unary!(log, log_, log_out, Log);
unary!(log1p, log1p_, log1p_out, Log1p);
unary!(log2, log2_, log2_out, Log2);
unary!(log10, log10_, log10_out, Log10);
variants!(add, add_, add_out, Add, rhs: &[Tensor], alpha: f64; Args { rhs: Some(rhs), scalar: alpha.into(), ..Default::default() });
variants!(add_typed, add_typed_, add_typed_out, Add, rhs: &[Tensor], alpha: Scalar; Args { rhs: Some(rhs), scalar: alpha, ..Default::default() });
variants!(add_scalar, add_scalar_, add_scalar_out, Add, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(add_scalar_typed, add_scalar_typed_, add_scalar_typed_out, Add, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(add_scalars, add_scalars_, add_scalars_out, Add, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(add_scalars_typed, add_scalars_typed_, add_scalars_typed_out, Add, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(add_tensor, add_tensor_, add_tensor_out, Add, tensor: &Tensor, alpha: f64; Args { tensor: Some(tensor), scalar: alpha.into(), ..Default::default() });
variants!(add_tensor_typed, add_tensor_typed_, add_tensor_typed_out, Add, tensor: &Tensor, alpha: Scalar; Args { tensor: Some(tensor), scalar: alpha, ..Default::default() });
variants!(sub, sub_, sub_out, Sub, rhs: &[Tensor], alpha: f64; Args { rhs: Some(rhs), scalar: alpha.into(), ..Default::default() });
variants!(sub_typed, sub_typed_, sub_typed_out, Sub, rhs: &[Tensor], alpha: Scalar; Args { rhs: Some(rhs), scalar: alpha, ..Default::default() });
variants!(sub_scalar, sub_scalar_, sub_scalar_out, Sub, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(sub_scalar_typed, sub_scalar_typed_, sub_scalar_typed_out, Sub, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(sub_scalars, sub_scalars_, sub_scalars_out, Sub, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(sub_scalars_typed, sub_scalars_typed_, sub_scalars_typed_out, Sub, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(mul, mul_, mul_out, Mul, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(mul_scalar, mul_scalar_, mul_scalar_out, Mul, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(mul_scalar_typed, mul_scalar_typed_, mul_scalar_typed_out, Mul, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(mul_scalars, mul_scalars_, mul_scalars_out, Mul, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(mul_scalars_typed, mul_scalars_typed_, mul_scalars_typed_out, Mul, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(mul_tensor, mul_tensor_, mul_tensor_out, Mul, tensor: &Tensor; Args { tensor: Some(tensor), ..Default::default() });
variants!(div, div_, div_out, Div, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(div_scalar, div_scalar_, div_scalar_out, Div, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(div_scalar_typed, div_scalar_typed_, div_scalar_typed_out, Div, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(div_scalars, div_scalars_, div_scalars_out, Div, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(div_scalars_typed, div_scalars_typed_, div_scalars_typed_out, Div, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(div_tensor, div_tensor_, div_tensor_out, Div, tensor: &Tensor; Args { tensor: Some(tensor), ..Default::default() });
variants!(pow, pow_, pow_out, Pow, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(pow_scalar, pow_scalar_, pow_scalar_out, Pow, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(pow_scalar_typed, pow_scalar_typed_, pow_scalar_typed_out, Pow, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(pow_scalars, pow_scalars_, pow_scalars_out, Pow, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(pow_scalars_typed, pow_scalars_typed_, pow_scalars_typed_out, Pow, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(lerp, lerp_, lerp_out, Lerp, rhs: &[Tensor], weights: &[Tensor]; Args { rhs: Some(rhs), third: Some(weights), ..Default::default() });
variants!(lerp_scalar, lerp_scalar_, lerp_scalar_out, Lerp, rhs: &[Tensor], weight: f64; Args { rhs: Some(rhs), scalar: weight.into(), ..Default::default() });
variants!(lerp_scalar_typed, lerp_scalar_typed_, lerp_scalar_typed_out, Lerp, rhs: &[Tensor], weight: Scalar; Args { rhs: Some(rhs), scalar: weight, ..Default::default() });
variants!(lerp_scalars, lerp_scalars_, lerp_scalars_out, Lerp, rhs: &[Tensor], weights: &[f64]; Args { rhs: Some(rhs), scalars: Some(weights.into()), ..Default::default() });
variants!(lerp_scalars_typed, lerp_scalars_typed_, lerp_scalars_typed_out, Lerp, rhs: &[Tensor], weights: &[Scalar]; Args { rhs: Some(rhs), scalars: Some(weights.into()), ..Default::default() });
variants!(addcmul, addcmul_, addcmul_out, Addcmul, rhs: &[Tensor], third: &[Tensor], value: f64; Args { rhs: Some(rhs), third: Some(third), scalar: value.into(), ..Default::default() });
variants!(addcmul_typed, addcmul_typed_, addcmul_typed_out, Addcmul, rhs: &[Tensor], third: &[Tensor], value: Scalar; Args { rhs: Some(rhs), third: Some(third), scalar: value, ..Default::default() });
variants!(addcmul_scalars, addcmul_scalars_, addcmul_scalars_out, Addcmul, rhs: &[Tensor], third: &[Tensor], scalars: &[f64]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars.into()), ..Default::default() });
variants!(addcmul_scalars_typed, addcmul_scalars_typed_, addcmul_scalars_typed_out, Addcmul, rhs: &[Tensor], third: &[Tensor], scalars: &[Scalar]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars.into()), ..Default::default() });
variants!(addcmul_tensor, addcmul_tensor_, addcmul_tensor_out, Addcmul, rhs: &[Tensor], third: &[Tensor], scalars: &Tensor; Args { rhs: Some(rhs), third: Some(third), tensor: Some(scalars), ..Default::default() });
variants!(addcdiv, addcdiv_, addcdiv_out, Addcdiv, rhs: &[Tensor], third: &[Tensor], value: f64; Args { rhs: Some(rhs), third: Some(third), scalar: value.into(), ..Default::default() });
variants!(addcdiv_typed, addcdiv_typed_, addcdiv_typed_out, Addcdiv, rhs: &[Tensor], third: &[Tensor], value: Scalar; Args { rhs: Some(rhs), third: Some(third), scalar: value, ..Default::default() });
variants!(addcdiv_scalars, addcdiv_scalars_, addcdiv_scalars_out, Addcdiv, rhs: &[Tensor], third: &[Tensor], scalars: &[f64]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars.into()), ..Default::default() });
variants!(addcdiv_scalars_typed, addcdiv_scalars_typed_, addcdiv_scalars_typed_out, Addcdiv, rhs: &[Tensor], third: &[Tensor], scalars: &[Scalar]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars.into()), ..Default::default() });
variants!(addcdiv_tensor, addcdiv_tensor_, addcdiv_tensor_out, Addcdiv, rhs: &[Tensor], third: &[Tensor], scalars: &Tensor; Args { rhs: Some(rhs), third: Some(third), tensor: Some(scalars), ..Default::default() });

/// Raises a scalar base to each exponent tensor.
pub fn pow_base(base: f64, exponents: &[Tensor]) -> Result<Vec<Tensor>> {
    pow_base_typed(base.into(), exponents)
}

/// Raises a typed scalar base to each exponent tensor.
pub fn pow_base_typed(base: Scalar, exponents: &[Tensor]) -> Result<Vec<Tensor>> {
    out(
        Op::PowBase,
        exponents,
        Args {
            scalar: base,
            ..Default::default()
        },
    )
}
