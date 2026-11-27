//! Per-tensor reductions.

use tch::Kind;

use super::bridge::{Args, Op, out, out_into};
use super::{Result, Scalar, Tensor};

functional!(max, Max, ; Args::default());
with_output!(max_out, Max, ; Args::default());

functional!(norm, Norm, ord: f64, dtype: Option<Kind>; Args { scalar: ord.into(), option: dtype.map(scalar_type), ..Default::default() });
with_output!(norm_out, Norm, ord: f64, dtype: Option<Kind>; Args { scalar: ord.into(), option: dtype.map(scalar_type), ..Default::default() });
functional!(norm_typed, Norm, ord: Scalar, dtype: Option<Kind>; Args { scalar: ord, option: dtype.map(scalar_type), ..Default::default() });
with_output!(norm_typed_out, Norm, ord: Scalar, dtype: Option<Kind>; Args { scalar: ord, option: dtype.map(scalar_type), ..Default::default() });

functional!(powsum, Powsum, ord: f64, dtype: Option<Kind>; Args { scalar: ord.into(), option: dtype.map(scalar_type), ..Default::default() });
with_output!(powsum_out, Powsum, ord: f64, dtype: Option<Kind>; Args { scalar: ord.into(), option: dtype.map(scalar_type), ..Default::default() });
functional!(powsum_typed, Powsum, ord: Scalar, dtype: Option<Kind>; Args { scalar: ord, option: dtype.map(scalar_type), ..Default::default() });
with_output!(powsum_typed_out, Powsum, ord: Scalar, dtype: Option<Kind>; Args { scalar: ord, option: dtype.map(scalar_type), ..Default::default() });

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
