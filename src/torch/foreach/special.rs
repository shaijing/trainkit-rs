//! Trigonometric and special functions.

use super::bridge::{Args, Op, inplace, out};
use super::{Result, Tensor};
unary!(sin, sin_, Sin);
unary!(cos, cos_, Cos);
unary!(tan, tan_, Tan);
unary!(asin, asin_, Asin);
unary!(acos, acos_, Acos);
unary!(atan, atan_, Atan);
unary!(sinh, sinh_, Sinh);
unary!(cosh, cosh_, Cosh);
unary!(tanh, tanh_, Tanh);
unary!(sigmoid, sigmoid_, Sigmoid);
unary!(erf, erf_, Erf);
unary!(erfc, erfc_, Erfc);
unary!(lgamma, lgamma_, Lgamma);
