//! Elementwise comparisons and clamps.

use super::bridge::{Args, Op, inplace, out};
use super::{Result, Tensor};
variants!(maximum, maximum_, Maximum, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(maximum_scalar, maximum_scalar_, Maximum, scalar: f64; Args { scalar, ..Default::default() });
variants!(maximum_scalars, maximum_scalars_, Maximum, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(minimum, minimum_, Minimum, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(minimum_scalar, minimum_scalar_, Minimum, scalar: f64; Args { scalar, ..Default::default() });
variants!(minimum_scalars, minimum_scalars_, Minimum, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(clamp_min, clamp_min_, ClampMin, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(clamp_min_scalar, clamp_min_scalar_, ClampMin, scalar: f64; Args { scalar, ..Default::default() });
variants!(clamp_min_scalars, clamp_min_scalars_, ClampMin, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
variants!(clamp_max, clamp_max_, ClampMax, rhs: &[Tensor]; Args { rhs: Some(rhs), ..Default::default() });
variants!(clamp_max_scalar, clamp_max_scalar_, ClampMax, scalar: f64; Args { scalar, ..Default::default() });
variants!(clamp_max_scalars, clamp_max_scalars_, ClampMax, scalars: &[f64]; Args { scalars: Some(scalars), ..Default::default() });
