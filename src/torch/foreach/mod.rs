//! Tensor-list operations backed by ATen foreach.
//!
//! ATen validates dtype, device, shape, and autograd constraints and selects a
//! batched kernel or a fallback. Scalar arguments use Rust's f64 type.

use anyhow::Result;
use tch::Tensor;

mod bridge;
pub(crate) use bridge::check_error;

macro_rules! variants {
    ($name:ident, $inplace:ident, $op:ident, $( $arg:ident : $ty:ty ),*; $args:expr) => {
        pub fn $name(lhs: &[Tensor], $($arg: $ty),*) -> Result<Vec<Tensor>> {
            out(Op::$op, lhs, $args)
        }

        pub fn $inplace(lhs: &mut [Tensor], $($arg: $ty),*) -> Result<()> {
            inplace(Op::$op, lhs, $args)
        }
    };
}

macro_rules! unary {
    ($name:ident, $inplace:ident, $op:ident) => {
        variants!($name, $inplace, $op, ; Args::default());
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
