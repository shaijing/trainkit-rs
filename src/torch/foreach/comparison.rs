//! Elementwise comparisons and clamps.

use super::bridge::{Args, Op, inplace, out, out_into};
use super::{Result, Scalar, Tensor};
variants!(maximum, maximum_, maximum_out, Maximum, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(maximum_scalar, maximum_scalar_, maximum_scalar_out, Maximum, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(maximum_scalar_typed, maximum_scalar_typed_, maximum_scalar_typed_out, Maximum, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(maximum_scalars, maximum_scalars_, maximum_scalars_out, Maximum, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(maximum_scalars_typed, maximum_scalars_typed_, maximum_scalars_typed_out, Maximum, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(minimum, minimum_, minimum_out, Minimum, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(minimum_scalar, minimum_scalar_, minimum_scalar_out, Minimum, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(minimum_scalar_typed, minimum_scalar_typed_, minimum_scalar_typed_out, Minimum, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(minimum_scalars, minimum_scalars_, minimum_scalars_out, Minimum, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(minimum_scalars_typed, minimum_scalars_typed_, minimum_scalars_typed_out, Minimum, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(clamp_min, clamp_min_, clamp_min_out, ClampMin, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(clamp_min_scalar, clamp_min_scalar_, clamp_min_scalar_out, ClampMin, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(clamp_min_scalar_typed, clamp_min_scalar_typed_, clamp_min_scalar_typed_out, ClampMin, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(clamp_min_scalars, clamp_min_scalars_, clamp_min_scalars_out, ClampMin, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(clamp_min_scalars_typed, clamp_min_scalars_typed_, clamp_min_scalars_typed_out, ClampMin, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(clamp_max, clamp_max_, clamp_max_out, ClampMax, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(clamp_max_scalar, clamp_max_scalar_, clamp_max_scalar_out, ClampMax, scalar: f64; Args { scalar: scalar.into(), ..Default::default() });
variants!(clamp_max_scalar_typed, clamp_max_scalar_typed_, clamp_max_scalar_typed_out, ClampMax, scalar: Scalar; Args { scalar, ..Default::default() });
variants!(clamp_max_scalars, clamp_max_scalars_, clamp_max_scalars_out, ClampMax, scalars: &[f64]; Args { scalars: Some(scalars.into()), ..Default::default() });
variants!(clamp_max_scalars_typed, clamp_max_scalars_typed_, clamp_max_scalars_typed_out, ClampMax, scalars: &[Scalar]; Args { scalars: Some(scalars.into()), ..Default::default() });
