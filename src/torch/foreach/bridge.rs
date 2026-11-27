use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail, ensure};
use tch::Tensor;

// Keep this in sync with Op in bridge.cpp.
#[repr(u8)]
pub(super) enum Op {
    Neg = 0,
    Sqrt = 1,
    Rsqrt = 2,
    Reciprocal = 3,
    Abs = 4,
    Sign = 5,
    Ceil = 6,
    Floor = 7,
    Round = 8,
    Trunc = 9,
    Frac = 10,
    Exp = 11,
    Expm1 = 12,
    Log = 13,
    Log1p = 14,
    Log2 = 15,
    Log10 = 16,
    Sin = 17,
    Cos = 18,
    Tan = 19,
    Asin = 20,
    Acos = 21,
    Atan = 22,
    Sinh = 23,
    Cosh = 24,
    Tanh = 25,
    Sigmoid = 26,
    Erf = 27,
    Erfc = 28,
    Lgamma = 29,
    Zero = 30,
    Add = 31,
    Sub = 32,
    Mul = 33,
    Div = 34,
    Pow = 35,
    Maximum = 36,
    Minimum = 37,
    ClampMin = 38,
    ClampMax = 39,
    Lerp = 40,
    Addcmul = 41,
    Addcdiv = 42,
    PowBase = 43,
    Norm = 44,
    Max = 45,
    Powsum = 46,
    Mm = 47,
    Clone = 48,
    Copy = 49,
}

/// A concrete ATen scalar value. Each element of a scalar list retains its type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Complex { real: f64, imag: f64 },
}

impl Default for Scalar {
    fn default() -> Self {
        Self::Float(0.0)
    }
}

impl From<f64> for Scalar {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

#[repr(C)]
struct ScalarValue {
    bits: u64,
    imag: f64,
    kind: u8,
}

impl From<Scalar> for ScalarValue {
    fn from(value: Scalar) -> Self {
        let (bits, imag, kind) = match value {
            Scalar::Int(value) => (value as u64, 0.0, 0),
            Scalar::UInt(value) => (value, 0.0, 1),
            Scalar::Float(value) => (value.to_bits(), 0.0, 2),
            Scalar::Bool(value) => (u64::from(value), 0.0, 3),
            Scalar::Complex { real, imag } => (real.to_bits(), imag, 4),
        };
        Self { bits, imag, kind }
    }
}

pub(super) enum ScalarList<'a> {
    Floats(&'a [f64]),
    Typed(&'a [Scalar]),
}

impl<'a> From<&'a [f64]> for ScalarList<'a> {
    fn from(values: &'a [f64]) -> Self {
        Self::Floats(values)
    }
}

impl<'a> From<&'a [Scalar]> for ScalarList<'a> {
    fn from(values: &'a [Scalar]) -> Self {
        Self::Typed(values)
    }
}

impl ScalarList<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Floats(values) => values.len(),
            Self::Typed(values) => values.len(),
        }
    }

    fn encode(self) -> Vec<ScalarValue> {
        match self {
            Self::Floats(values) => values.iter().map(|&v| Scalar::Float(v).into()).collect(),
            Self::Typed(values) => values.iter().copied().map(Into::into).collect(),
        }
    }
}

#[derive(Default)]
pub(super) struct Args<'a> {
    pub rhs: Option<&'a [Tensor]>,
    pub third: Option<&'a [Tensor]>,
    pub tensor: Option<&'a Tensor>,
    pub scalars: Option<ScalarList<'a>>,
    pub scalar: Scalar,
    pub option: Option<u8>,
}

#[repr(C)]
struct Request {
    lhs: *const *const c_void,
    rhs: *const *const c_void,
    third: *const *const c_void,
    tensor: *const c_void,
    scalars: *const ScalarValue,
    output: *const *mut c_void,
    count: usize,
    scalar: ScalarValue,
    option: i32,
    write_output: bool,
}

unsafe extern "C" {
    fn can_tensor_foreach(op: Op, request: &Request) -> *const c_char;
}

/// A non-null pointer must be the current error from a foreach bridge.
unsafe fn check_error(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        bail!("ATen foreach: {message}");
    }
    Ok(())
}

fn handles(tensors: Option<&[Tensor]>) -> Option<Vec<*const c_void>> {
    tensors.map(|tensors| {
        tensors
            .iter()
            .map(|tensor| tensor.as_ptr().cast())
            .collect()
    })
}

fn run(
    op: Op,
    lhs: &[Tensor],
    args: Args<'_>,
    output: Option<&mut [Tensor]>,
    write_output: bool,
) -> Result<()> {
    let count = lhs.len();
    ensure!(
        args.rhs.is_none_or(|list| list.len() == count)
            && args.third.is_none_or(|list| list.len() == count)
            && args.scalars.as_ref().is_none_or(|list| list.len() == count)
            && output.as_ref().is_none_or(|list| list.len() == count),
        "foreach lists must have the same length"
    );
    if count == 0 {
        return Ok(());
    }
    let lhs = handles(Some(lhs)).unwrap();
    let rhs = handles(args.rhs);
    let third = handles(args.third);
    let output = output.map(|tensors| {
        tensors
            .iter_mut()
            .map(|tensor| tensor.as_mut_ptr().cast())
            .collect::<Vec<_>>()
    });
    let scalars = args.scalars.map(ScalarList::encode);
    let request = Request {
        lhs: lhs.as_ptr(),
        rhs: rhs.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        third: third.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        tensor: args
            .tensor
            .map_or(ptr::null(), |tensor| tensor.as_ptr().cast()),
        scalars: scalars.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        output: output.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        count,
        scalar: args.scalar.into(),
        option: args.option.map_or(-1, i32::from),
        write_output,
    };
    // All input and output handles remain alive for the synchronous call.
    unsafe { check_error(can_tensor_foreach(op, &request)) }
}

pub(super) fn out(op: Op, lhs: &[Tensor], args: Args<'_>) -> Result<Vec<Tensor>> {
    let mut output: Vec<_> = (0..lhs.len()).map(|_| Tensor::new()).collect();
    run(op, lhs, args, Some(&mut output), false)?;
    Ok(output)
}

pub(super) fn inplace(op: Op, lhs: &mut [Tensor], args: Args<'_>) -> Result<()> {
    run(op, lhs, args, None, false)
}

pub(super) fn out_into(
    op: Op,
    lhs: &[Tensor],
    args: Args<'_>,
    output: &mut [Tensor],
) -> Result<()> {
    run(op, lhs, args, Some(output), true)
}
