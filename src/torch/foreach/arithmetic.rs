//! Arithmetic and elementary math.

use super::bridge::{Args, Op, inplace, out};
use super::{Result, Tensor};
unary!(neg, neg_, Neg);
unary!(sqrt, sqrt_, Sqrt);
unary!(rsqrt, rsqrt_, Rsqrt);
unary!(reciprocal, reciprocal_, Reciprocal);
unary!(abs, abs_, Abs);
unary!(sign, sign_, Sign);
unary!(ceil, ceil_, Ceil);
unary!(floor, floor_, Floor);
unary!(round, round_, Round);
unary!(trunc, trunc_, Trunc);
unary!(frac, frac_, Frac);
unary!(exp, exp_, Exp);
unary!(expm1, expm1_, Expm1);
unary!(log, log_, Log);
unary!(log1p, log1p_, Log1p);
unary!(log2, log2_, Log2);
unary!(log10, log10_, Log10);
variants!(add, add_, Add, rhs: &[Tensor], alpha: f64; Args { rhs: Some(rhs), scalar: alpha, ..Default::default() });
variants!(add_scalar, add_scalar_, Add, scalar: f64; Args { scalar, ..Default::default() });
variants!(add_scalars, add_scalars_, Add, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(add_tensor, add_tensor_, Add, tensor: &Tensor, alpha: f64; Args { tensor: Some(tensor), scalar: alpha, ..Default::default() });
variants!(sub, sub_, Sub, rhs: &[Tensor], alpha: f64; Args { rhs: Some(rhs), scalar: alpha, ..Default::default() });
variants!(sub_scalar, sub_scalar_, Sub, scalar: f64; Args { scalar, ..Default::default() });
variants!(sub_scalars, sub_scalars_, Sub, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(mul, mul_, Mul, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(mul_scalar, mul_scalar_, Mul, scalar: f64; Args { scalar, ..Default::default() });
variants!(mul_scalars, mul_scalars_, Mul, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(mul_tensor, mul_tensor_, Mul, tensor: &Tensor; Args { tensor: Some(tensor), ..Default::default() });
variants!(div, div_, Div, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(div_scalar, div_scalar_, Div, scalar: f64; Args { scalar, ..Default::default() });
variants!(div_scalars, div_scalars_, Div, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(div_tensor, div_tensor_, Div, tensor: &Tensor; Args { tensor: Some(tensor), ..Default::default() });
variants!(pow, pow_, Pow, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(pow_scalar, pow_scalar_, Pow, scalar: f64; Args { scalar, ..Default::default() });
variants!(pow_scalars, pow_scalars_, Pow, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(lerp, lerp_, Lerp, rhs: &[Tensor], weights: &[Tensor]; Args { rhs: Some(rhs), third: Some(weights), ..Default::default() });
variants!(lerp_scalar, lerp_scalar_, Lerp, rhs: &[Tensor], weight: f64; Args { rhs: Some(rhs), scalar: weight, ..Default::default() });
variants!(lerp_scalars, lerp_scalars_, Lerp, rhs: &[Tensor], weights: &[f64]; Args { rhs: Some(rhs), scalars: Some(weights), ..Default::default() });
variants!(addcmul, addcmul_, Addcmul, rhs: &[Tensor], third: &[Tensor], value: f64; Args { rhs: Some(rhs), third: Some(third), scalar: value, ..Default::default() });
variants!(addcmul_scalars, addcmul_scalars_, Addcmul, rhs: &[Tensor], third: &[Tensor], scalars: &[f64]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars), ..Default::default() });
variants!(addcmul_tensor, addcmul_tensor_, Addcmul, rhs: &[Tensor], third: &[Tensor], scalars: &Tensor; Args { rhs: Some(rhs), third: Some(third), tensor: Some(scalars), ..Default::default() });
variants!(addcdiv, addcdiv_, Addcdiv, rhs: &[Tensor], third: &[Tensor], value: f64; Args { rhs: Some(rhs), third: Some(third), scalar: value, ..Default::default() });
variants!(addcdiv_scalars, addcdiv_scalars_, Addcdiv, rhs: &[Tensor], third: &[Tensor], scalars: &[f64]; Args { rhs: Some(rhs), third: Some(third), scalars: Some(scalars), ..Default::default() });
variants!(addcdiv_tensor, addcdiv_tensor_, Addcdiv, rhs: &[Tensor], third: &[Tensor], scalars: &Tensor; Args { rhs: Some(rhs), third: Some(third), tensor: Some(scalars), ..Default::default() });

/// Raises a scalar base to each exponent tensor.
pub fn pow_base(base: f64, exponents: &[Tensor]) -> Result<Vec<Tensor>> {
    out(
        Op::PowBase,
        exponents,
        Args {
            scalar: base,
            ..Default::default()
        },
    )
}
