//! Tensor creation and copying.

use super::bridge::{Args, Op, inplace, out, out_into};
use super::{Result, Scalar, Tensor};
unary!(zero, zero_, zero_out, Zero);
variants!(copy, copy_, copy_out, Copy, rhs: &[Tensor], non_blocking: bool; Args { rhs: Some(rhs), scalar: Scalar::Bool(non_blocking), ..Default::default() });

/// ATen memory layout for newly cloned tensors.
#[repr(u8)]
#[derive(Debug, Clone, Copy)]
pub enum MemoryFormat {
    Contiguous = 0,
    Preserve = 1,
    ChannelsLast = 2,
    ChannelsLast3d = 3,
}

functional!(clone, Clone, memory_format: Option<MemoryFormat>; Args { option: memory_format.map(|format| format as u8), ..Default::default() });
with_output!(clone_out, Clone, memory_format: Option<MemoryFormat>; Args { option: memory_format.map(|format| format as u8), ..Default::default() });

pub fn mm(lhs: &[Tensor], rhs: &[Tensor]) -> Result<Vec<Tensor>> {
    out(
        Op::Mm,
        lhs,
        Args {
            rhs: Some(rhs),
            ..Default::default()
        },
    )
}
