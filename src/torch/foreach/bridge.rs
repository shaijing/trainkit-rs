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

#[derive(Default)]
pub(super) struct Args<'a> {
    pub rhs: Option<&'a [Tensor]>,
    pub third: Option<&'a [Tensor]>,
    pub tensor: Option<&'a Tensor>,
    pub scalars: Option<&'a [f64]>,
    pub scalar: f64,
    pub option: Option<u8>,
}

#[repr(C)]
struct Request {
    lhs: *const *const c_void,
    rhs: *const *const c_void,
    third: *const *const c_void,
    tensor: *const c_void,
    scalars: *const f64,
    output: *const *mut c_void,
    count: usize,
    scalar: f64,
    option: i32,
}

unsafe extern "C" {
    fn can_tensor_foreach(op: Op, request: &Request) -> *const c_char;
}

/// A non-null pointer must be the current error from a foreach bridge.
pub(crate) unsafe fn check_error(error: *const c_char) -> Result<()> {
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

fn run(op: Op, lhs: &[Tensor], args: Args<'_>, output: Option<&mut [Tensor]>) -> Result<()> {
    let count = lhs.len();
    ensure!(
        args.rhs.is_none_or(|list| list.len() == count)
            && args.third.is_none_or(|list| list.len() == count)
            && args.scalars.is_none_or(|list| list.len() == count),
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
    let request = Request {
        lhs: lhs.as_ptr(),
        rhs: rhs.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        third: third.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        tensor: args
            .tensor
            .map_or(ptr::null(), |tensor| tensor.as_ptr().cast()),
        scalars: args.scalars.map_or(ptr::null(), |list| list.as_ptr()),
        output: output.as_ref().map_or(ptr::null(), |list| list.as_ptr()),
        count,
        scalar: args.scalar,
        option: args.option.map_or(-1, i32::from),
    };
    // All input and output handles remain alive for the synchronous call.
    unsafe { check_error(can_tensor_foreach(op, &request)) }
}

pub(super) fn out(op: Op, lhs: &[Tensor], args: Args<'_>) -> Result<Vec<Tensor>> {
    let mut output: Vec<_> = (0..lhs.len()).map(|_| Tensor::new()).collect();
    run(op, lhs, args, Some(&mut output))?;
    Ok(output)
}

pub(super) fn inplace(op: Op, lhs: &mut [Tensor], args: Args<'_>) -> Result<()> {
    run(op, lhs, args, None)
}
