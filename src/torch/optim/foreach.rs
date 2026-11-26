use std::ffi::{CStr, c_char, c_void};

use anyhow::{Result, bail};
use tch::{Device, Tensor};

use super::{adam::AdamOptions, sgd::SgdConfig};

pub(super) fn enabled(setting: Option<bool>, device: Device) -> bool {
    setting.unwrap_or(matches!(device, Device::Cuda(_)))
}

#[repr(C)]
pub(super) struct SgdItem {
    param: *const c_void,
    grad: *const c_void,
    buffer: *mut c_void,
}

impl SgdItem {
    pub(super) fn new(param: &Tensor, grad: &Tensor, buffer: Option<&mut Tensor>) -> Self {
        Self {
            param: param.as_ptr().cast(),
            grad: grad.as_ptr().cast(),
            buffer: buffer.map_or(std::ptr::null_mut(), |tensor| tensor.as_mut_ptr().cast()),
        }
    }
}

#[repr(C)]
pub(super) struct AdamItem {
    param: *const c_void,
    grad: *const c_void,
    mean: *const c_void,
    variance: *const c_void,
    maximum: *const c_void,
    step: u64,
}

impl AdamItem {
    pub(super) fn new(
        param: &Tensor,
        grad: &Tensor,
        state: &super::adam::AdamParameterState,
        step: u64,
    ) -> Self {
        Self {
            param: param.as_ptr().cast(),
            grad: grad.as_ptr().cast(),
            mean: state.exp_avg.as_ptr().cast(),
            variance: state.exp_avg_sq.as_ptr().cast(),
            maximum: state
                .max_exp_avg_sq
                .as_ref()
                .map_or(std::ptr::null(), |tensor| tensor.as_ptr().cast()),
            step,
        }
    }
}

unsafe extern "C" {
    fn can_sgd_foreach(
        items: *const SgdItem,
        count: usize,
        lr: f64,
        momentum: f64,
        dampening: f64,
        decay: f64,
        nesterov: bool,
        maximize: bool,
    ) -> *const c_char;

    fn can_adam_foreach(
        items: *const AdamItem,
        count: usize,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        decay: f64,
        decoupled: bool,
        amsgrad: bool,
        maximize: bool,
    ) -> *const c_char;
}

fn check_error(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge keeps the error string in thread-local storage.
        let message = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        bail!("ATen foreach: {message}");
    }
    Ok(())
}

/// The tensors referenced by every item must remain alive through the call.
pub(super) unsafe fn sgd(items: &[SgdItem], config: SgdConfig) -> Result<()> {
    let error = unsafe {
        can_sgd_foreach(
            items.as_ptr(),
            items.len(),
            config.lr,
            config.momentum,
            config.dampening,
            config.weight_decay,
            config.nesterov,
            config.maximize,
        )
    };
    check_error(error)
}

/// The tensors referenced by every item must remain alive through the call.
pub(super) unsafe fn adam<const DECOUPLED: bool>(
    items: &[AdamItem],
    config: AdamOptions<DECOUPLED>,
) -> Result<()> {
    let error = unsafe {
        can_adam_foreach(
            items.as_ptr(),
            items.len(),
            config.lr,
            config.betas.0,
            config.betas.1,
            config.eps,
            config.weight_decay,
            DECOUPLED,
            config.amsgrad,
            config.maximize,
        )
    };
    check_error(error)
}
