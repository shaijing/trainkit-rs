use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail};

unsafe extern "C" {
    fn trainkit_inference_mode_enabled() -> bool;
    fn trainkit_inference_mode_enter(enabled: bool, guard: *mut *mut c_void) -> *const c_char;
    fn trainkit_inference_mode_exit(guard: *mut c_void);
}

/// Returns whether inference mode is enabled on the calling thread.
pub fn is_inference_mode_enabled() -> bool {
    unsafe { trainkit_inference_mode_enabled() }
}

/// Runs a synchronous closure with inference mode set on the calling thread.
///
/// Enabling inference mode disables autograd and creates inference tensors
/// without version counters. LibTorch restricts using these tensors in autograd
/// and mutating them outside inference mode.
///
/// Passing `false` temporarily disables inference mode and enables grad mode.
/// Both modes return to their previous values on return or panic.
pub fn inference_mode<T>(enabled: bool, f: impl FnOnce() -> T) -> Result<T> {
    struct Guard(*mut c_void);

    impl Drop for Guard {
        fn drop(&mut self) {
            // The owning guard never leaves the calling thread.
            unsafe { trainkit_inference_mode_exit(self.0) }
        }
    }

    let mut guard = ptr::null_mut();
    let error = unsafe { trainkit_inference_mode_enter(enabled, &mut guard) };
    if !error.is_null() {
        bail!(
            "LibTorch inference mode: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    let _guard = Guard(guard);
    Ok(f())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind, Tensor, no_grad_guard};

    #[test]
    fn inference_mode_nests_and_restores_thread_local_autograd() -> Result<()> {
        let param = Tensor::ones([], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let no_grad = no_grad_guard();
        assert!(!is_inference_mode_enabled());

        inference_mode(true, || -> Result<()> {
            assert!(is_inference_mode_enabled());
            let output = param.f_mul_scalar(2.0)?;
            assert!(output.f_is_inference()?);
            assert!(!output.requires_grad());

            inference_mode(false, || -> Result<()> {
                assert!(!is_inference_mode_enabled());
                assert!(param.f_mul_scalar(2.0)?.requires_grad());
                Ok(())
            })??;
            assert!(is_inference_mode_enabled());
            assert!(
                !std::thread::spawn(is_inference_mode_enabled)
                    .join()
                    .unwrap()
            );
            Ok(())
        })??;
        assert!(!is_inference_mode_enabled());
        assert!(!param.f_mul_scalar(2.0)?.requires_grad());

        let panic = std::panic::catch_unwind(|| {
            let _ = inference_mode(true, || panic!("check inference mode restoration"));
        });
        assert!(panic.is_err());
        assert!(!is_inference_mode_enabled());
        assert!(!param.f_mul_scalar(2.0)?.requires_grad());
        drop(no_grad);
        assert!(param.f_mul_scalar(2.0)?.requires_grad());
        Ok(())
    }
}
