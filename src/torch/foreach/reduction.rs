//! Per-tensor reductions.

use tch::Kind;

use super::bridge::{Args, Op, out};
use super::{Result, Tensor};

pub fn max(lhs: &[Tensor]) -> Result<Vec<Tensor>> {
    out(Op::Max, lhs, Args::default())
}

pub fn norm(lhs: &[Tensor], ord: f64, dtype: Option<Kind>) -> Result<Vec<Tensor>> {
    out(
        Op::Norm,
        lhs,
        Args {
            scalar: ord,
            option: dtype.map(scalar_type),
            ..Default::default()
        },
    )
}

pub fn powsum(lhs: &[Tensor], ord: f64, dtype: Option<Kind>) -> Result<Vec<Tensor>> {
    out(
        Op::Powsum,
        lhs,
        Args {
            scalar: ord,
            option: dtype.map(scalar_type),
            ..Default::default()
        },
    )
}

fn scalar_type(kind: Kind) -> u8 {
    // Values follow c10::ScalarType and tch's Kind mapping.
    match kind {
        Kind::Uint8 => 0,
        Kind::Int8 => 1,
        Kind::Int16 => 2,
        Kind::Int => 3,
        Kind::Int64 => 4,
        Kind::Half => 5,
        Kind::Float => 6,
        Kind::Double => 7,
        Kind::ComplexHalf => 8,
        Kind::ComplexFloat => 9,
        Kind::ComplexDouble => 10,
        Kind::Bool => 11,
        Kind::QInt8 => 12,
        Kind::QUInt8 => 13,
        Kind::QInt32 => 14,
        Kind::BFloat16 => 15,
        Kind::Float8e5m2 => 23,
        Kind::Float8e4m3fn => 24,
        Kind::Float8e5m2fnuz => 25,
        Kind::Float8e4m3fnuz => 26,
    }
}
