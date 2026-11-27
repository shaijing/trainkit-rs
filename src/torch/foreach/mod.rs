//! Tensor-list operations backed by ATen foreach.
//!
//! ATen validates dtype, device, shape, and autograd constraints and selects a
//! batched kernel or a fallback. Functions ending in `_out` write to
//! caller-provided tensors. Functions with `_typed` in their name accept
//! [`Scalar`] values and preserve their ATen scalar types.

use anyhow::Result;
use tch::Tensor;

mod bridge;

pub use bridge::Scalar;

macro_rules! functional {
    ($name:ident, $op:ident, $( $arg:ident : $ty:ty ),*; $args:expr) => {
        pub fn $name(lhs: &[Tensor], $($arg: $ty),*) -> Result<Vec<Tensor>> {
            out(Op::$op, lhs, $args)
        }
    };
}

macro_rules! with_output {
    ($name:ident, $op:ident, $( $arg:ident : $ty:ty ),*; $args:expr) => {
        pub fn $name(lhs: &[Tensor], $($arg: $ty,)* output: &mut [Tensor]) -> Result<()> {
            out_into(Op::$op, lhs, $args, output)
        }
    };
}

macro_rules! variants {
    ($name:ident, $inplace:ident, $out:ident, $op:ident, $( $arg:ident : $ty:ty ),*; $args:expr) => {
        functional!($name, $op, $($arg: $ty),*; $args);
        with_output!($out, $op, $($arg: $ty),*; $args);

        pub fn $inplace(lhs: &mut [Tensor], $($arg: $ty),*) -> Result<()> {
            inplace(Op::$op, lhs, $args)
        }
    };
}

macro_rules! unary {
    ($name:ident, $inplace:ident, $out:ident, $op:ident) => {
        variants!($name, $inplace, $out, $op, ; Args::default());
    };
}

pub mod arithmetic;
pub mod comparison;
pub mod reduction;
pub mod special;
pub mod tensor;

pub use arithmetic::*;
pub use comparison::*;
pub use reduction::*;
pub use special::*;
pub use tensor::*;

#[cfg(test)]
mod tests;
