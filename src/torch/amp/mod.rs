use std::ffi::{CStr, c_char, c_void};

use anyhow::{Result, bail};
use tch::Tensor;

pub mod autocast;
mod grad_scaler;

pub use grad_scaler::{GradScaler, GradScalerConfig, GradScalerState, UnscaledGradients};

unsafe extern "C" {
    fn can_amp_foreach_non_finite_check_and_unscale(
        gradients: *const *mut c_void,
        count: usize,
        found_inf: *mut c_void,
        inv_scale: *const c_void,
    ) -> *const c_char;
}

/// Multiplies gradients by `inv_scale` in place and sets `found_inf` to 1
/// if any gradient contains a NaN or infinity.
///
/// Initialize `found_inf` to zero before the first batch. ATen leaves it
/// unchanged for a finite or empty batch so it can accumulate across calls.
pub fn foreach_non_finite_check_and_unscale_(
    gradients: &mut [Tensor],
    found_inf: &mut Tensor,
    inv_scale: &Tensor,
) -> Result<()> {
    if gradients.is_empty() {
        return Ok(());
    }
    let gradients: Vec<_> = gradients
        .iter_mut()
        .map(|tensor| tensor.as_mut_ptr().cast())
        .collect();
    // All handles stay alive for the synchronous call.
    let error = unsafe {
        can_amp_foreach_non_finite_check_and_unscale(
            gradients.as_ptr(),
            gradients.len(),
            found_inf.as_mut_ptr().cast(),
            inv_scale.as_ptr().cast(),
        )
    };
    if !error.is_null() {
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        bail!("ATen AMP: {message}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    #[test]
    fn foreach_unscale_updates_gradients_and_accumulates_non_finite_flag() -> Result<()> {
        check_unscale(Device::Cpu)?;
        if tch::Cuda::is_available() {
            check_unscale(Device::Cuda(0))?;
        }
        Ok(())
    }

    fn check_unscale(device: Device) -> Result<()> {
        let mut found_inf = Tensor::zeros([], (Kind::Float, device));
        let inv_scale = Tensor::full([], 0.25, (Kind::Float, device));
        let mut finite = [
            Tensor::full([2], 8.0, (Kind::Float, device)),
            Tensor::full([2], 16.0, (Kind::Float, device)),
        ];
        foreach_non_finite_check_and_unscale_(&mut finite, &mut found_inf, &inv_scale)?;
        assert_eq!(finite[0].f_double_value(&[0])?, 2.0);
        assert_eq!(finite[1].f_double_value(&[1])?, 4.0);
        assert_eq!(found_inf.f_double_value(&[])?, 0.0);

        let mut invalid = [Tensor::full([2], f64::NAN, (Kind::Float, device))];
        foreach_non_finite_check_and_unscale_(&mut invalid, &mut found_inf, &inv_scale)?;
        foreach_non_finite_check_and_unscale_(&mut finite, &mut found_inf, &inv_scale)?;
        foreach_non_finite_check_and_unscale_(&mut [], &mut found_inf, &inv_scale)?;
        assert_eq!(found_inf.f_double_value(&[])?, 1.0);
        Ok(())
    }
}
