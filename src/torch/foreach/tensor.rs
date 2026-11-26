//! Tensor creation and copying.

use super::bridge::{Args, Op, inplace, out};
use super::{Result, Tensor};
unary!(zero, zero_, Zero);
variants!(copy, copy_, Copy, rhs: &[Tensor], non_blocking: bool; Args { rhs: Some(rhs), scalar: f64::from(non_blocking), ..Default::default() });

/// ATen memory layout for newly cloned tensors.
#[repr(u8)]
#[derive(Debug, Clone, Copy)]
pub enum MemoryFormat {
    Contiguous = 0,
    Preserve = 1,
    ChannelsLast = 2,
    ChannelsLast3d = 3,
}

pub fn clone(lhs: &[Tensor], memory_format: Option<MemoryFormat>) -> Result<Vec<Tensor>> {
    out(
        Op::Clone,
        lhs,
        Args {
            option: memory_format.map(|format| format as u8),
            ..Default::default()
        },
    )
}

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
