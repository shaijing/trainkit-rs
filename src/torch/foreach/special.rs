//! Trigonometric and special functions.

use super::bridge::{Args, Op, inplace, out, out_into};
use super::{Result, Tensor};
unary!(sin, sin_, sin_out, Sin);
unary!(cos, cos_, cos_out, Cos);
unary!(tan, tan_, tan_out, Tan);
unary!(asin, asin_, asin_out, Asin);
unary!(acos, acos_, acos_out, Acos);
unary!(atan, atan_, atan_out, Atan);
unary!(sinh, sinh_, sinh_out, Sinh);
unary!(cosh, cosh_, cosh_out, Cosh);
unary!(tanh, tanh_, tanh_out, Tanh);
unary!(sigmoid, sigmoid_, sigmoid_out, Sigmoid);
unary!(erf, erf_, erf_out, Erf);
unary!(erfc, erfc_, erfc_out, Erfc);
unary!(lgamma, lgamma_, lgamma_out, Lgamma);
