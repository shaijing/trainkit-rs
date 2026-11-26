//! Tensor-list operations backed by ATen foreach.
//!
//! Pass compatible tensor lists as you would to PyTorch. ATen selects a batched
//! kernel or its fallback and enforces dtype, device, shape, and autograd rules.
//! Grouping tensors for a fast path is the caller's responsibility.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail, ensure};
use tch::Tensor;

#[repr(u8)]
enum BinaryOp {
    Add,
    Mul,
    Div,
}

unsafe extern "C" {
    fn can_tensor_foreach_binary(
        op: BinaryOp,
        lhs: *const *const c_void,
        rhs: *const *const c_void,
        output: *const *mut c_void,
        count: usize,
        scalar: f64,
    ) -> *const c_char;
}

/// A non-null pointer must be the current error from the foreach bridge.
pub(super) unsafe fn check_error(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge keeps the error string in thread-local storage.
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        bail!("ATen foreach: {message}");
    }
    Ok(())
}

fn binary(
    op: BinaryOp,
    lhs: &[Tensor],
    rhs: Option<&[Tensor]>,
    scalar: f64,
    output: Option<&mut [Tensor]>,
) -> Result<()> {
    if let Some(rhs) = rhs {
        ensure!(
            lhs.len() == rhs.len(),
            "foreach tensor lists must have the same length"
        );
    }
    if lhs.is_empty() {
        return Ok(());
    }

    let pointers = |tensors: &[Tensor]| {
        tensors
            .iter()
            .map(|tensor| tensor.as_ptr().cast::<c_void>())
            .collect::<Vec<_>>()
    };
    let left = pointers(lhs);
    let right = rhs.map(pointers);
    let output = output.map(|tensors| {
        tensors
            .iter_mut()
            .map(|tensor| tensor.as_mut_ptr().cast::<c_void>())
            .collect::<Vec<_>>()
    });
    // Every handle remains alive through the synchronous call. With output
    // provided, ATen writes new tensors into the preallocated handles.
    let error = unsafe {
        can_tensor_foreach_binary(
            op,
            left.as_ptr(),
            right
                .as_ref()
                .map_or(ptr::null(), |handles| handles.as_ptr()),
            output
                .as_ref()
                .map_or(ptr::null(), |handles| handles.as_ptr()),
            left.len(),
            scalar,
        )
    };
    unsafe { check_error(error) }
}

fn out(op: BinaryOp, lhs: &[Tensor], rhs: Option<&[Tensor]>, scalar: f64) -> Result<Vec<Tensor>> {
    let mut output: Vec<_> = (0..lhs.len()).map(|_| Tensor::new()).collect();
    binary(op, lhs, rhs, scalar, Some(&mut output))?;
    Ok(output)
}

/// Returns `lhs[i] + alpha * rhs[i]` for each tensor pair.
pub fn add(lhs: &[Tensor], rhs: &[Tensor], alpha: f64) -> Result<Vec<Tensor>> {
    out(BinaryOp::Add, lhs, Some(rhs), alpha)
}

/// Updates each left-hand tensor with `lhs[i] + alpha * rhs[i]`.
pub fn add_(lhs: &mut [Tensor], rhs: &[Tensor], alpha: f64) -> Result<()> {
    binary(BinaryOp::Add, lhs, Some(rhs), alpha, None)
}

pub fn add_scalar(lhs: &[Tensor], scalar: f64) -> Result<Vec<Tensor>> {
    out(BinaryOp::Add, lhs, None, scalar)
}

pub fn add_scalar_(lhs: &mut [Tensor], scalar: f64) -> Result<()> {
    binary(BinaryOp::Add, lhs, None, scalar, None)
}

pub fn mul(lhs: &[Tensor], rhs: &[Tensor]) -> Result<Vec<Tensor>> {
    out(BinaryOp::Mul, lhs, Some(rhs), 0.0)
}

pub fn mul_(lhs: &mut [Tensor], rhs: &[Tensor]) -> Result<()> {
    binary(BinaryOp::Mul, lhs, Some(rhs), 0.0, None)
}

pub fn mul_scalar(lhs: &[Tensor], scalar: f64) -> Result<Vec<Tensor>> {
    out(BinaryOp::Mul, lhs, None, scalar)
}

pub fn mul_scalar_(lhs: &mut [Tensor], scalar: f64) -> Result<()> {
    binary(BinaryOp::Mul, lhs, None, scalar, None)
}

pub fn div(lhs: &[Tensor], rhs: &[Tensor]) -> Result<Vec<Tensor>> {
    out(BinaryOp::Div, lhs, Some(rhs), 0.0)
}

pub fn div_(lhs: &mut [Tensor], rhs: &[Tensor]) -> Result<()> {
    binary(BinaryOp::Div, lhs, Some(rhs), 0.0, None)
}

pub fn div_scalar(lhs: &[Tensor], scalar: f64) -> Result<Vec<Tensor>> {
    out(BinaryOp::Div, lhs, None, scalar)
}

pub fn div_scalar_(lhs: &mut [Tensor], scalar: f64) -> Result<()> {
    binary(BinaryOp::Div, lhs, None, scalar, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    #[test]
    fn foreach_binary_ops_match_tensor_ops() -> Result<()> {
        check_ops(Device::Cpu)?;
        if tch::Cuda::is_available() {
            check_ops(Device::Cuda(0))?;
        }
        Ok(())
    }

    fn check_ops(device: Device) -> Result<()> {
        let tensor = |value| Tensor::f_full([8], value, (Kind::Float, device));
        let lhs = [tensor(8.0)?, tensor(12.0)?];
        let rhs = [tensor(2.0)?, tensor(3.0)?];
        let sum = add(&lhs, &rhs, 0.5)?;
        let product = mul(&lhs, &rhs)?;
        let quotient = div(&lhs, &rhs)?;
        for i in 0..lhs.len() {
            assert!(sum[i].f_equal(&lhs[i].f_add(&rhs[i].f_mul_scalar(0.5)?)?)?);
            assert!(product[i].f_equal(&lhs[i].f_mul(&rhs[i])?)?);
            assert!(quotient[i].f_equal(&tensor(4.0)?)?);
        }

        let mut inplace = mul_scalar(&lhs, 2.0)?;
        div_scalar_(&mut inplace, 2.0)?;
        add_(&mut inplace, &rhs, 0.5)?;
        for (actual, expected) in inplace.iter().zip(&sum) {
            assert!(actual.f_equal(expected)?);
        }

        assert!(div(&lhs, &rhs[..1]).is_err());
        assert!(add(&[], &[], 1.0)?.is_empty());
        Ok(())
    }
}
