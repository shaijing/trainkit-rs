use std::ffi::{CStr, c_char, c_void};

use anyhow::{Result, bail, ensure};
use tch::{Device, Kind, Tensor};

use super::{adam::AdamOptions, sgd::SgdConfig};

unsafe extern "C" {
    fn trainkit_fused_adam(
        count: usize,
        params: *const *const c_void,
        grads: *const *const c_void,
        means: *const *const c_void,
        variances: *const *const c_void,
        maxima: *const *const c_void,
        steps: *const *const c_void,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
        amsgrad: bool,
        maximize: bool,
        decoupled: bool,
    ) -> *const c_char;

    fn trainkit_fused_sgd(
        count: usize,
        params: *const *const c_void,
        grads: *const *const c_void,
        buffers: *const *const c_void,
        weight_decay: f64,
        momentum: f64,
        lr: f64,
        dampening: f64,
        nesterov: bool,
        maximize: bool,
        first_step: bool,
    ) -> *const c_char;
}

// The kernels walk flat buffers. Restrict the fast path to matching contiguous
// layouts and let the existing paths handle views and other backends.
pub(super) fn eligible(param: &Tensor, grad: &Tensor) -> bool {
    matches!(param.device(), Device::Cpu | Device::Cuda(_))
        && matches!(
            param.kind(),
            Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double
        )
        && param.numel() != 0
        && param.is_contiguous()
        && grad.is_contiguous()
}

fn pointers(tensors: &[Tensor]) -> Vec<*const c_void> {
    tensors
        .iter()
        .map(|tensor| tensor.as_ptr().cast())
        .collect()
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge owns the thread-local message until the next bridge error.
        bail!(
            "ATen fused optimizer: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

pub(super) fn adam<const DECOUPLED: bool>(
    params: &[Tensor],
    grads: &[Tensor],
    means: &[Tensor],
    variances: &[Tensor],
    maxima: &[Tensor],
    steps: &[Tensor],
    config: AdamOptions<DECOUPLED>,
) -> Result<()> {
    let count = params.len();
    ensure!(
        [grads, means, variances, steps]
            .iter()
            .all(|list| list.len() == count)
            && maxima.len() == if config.amsgrad { count } else { 0 },
        "inconsistent fused Adam tensor lists"
    );
    let [params, grads, means, variances, maxima, steps] =
        [params, grads, means, variances, maxima, steps].map(pointers);
    // The caller builds one handle per parameter for each required list.
    check(unsafe {
        trainkit_fused_adam(
            params.len(),
            params.as_ptr(),
            grads.as_ptr(),
            means.as_ptr(),
            variances.as_ptr(),
            maxima.as_ptr(),
            steps.as_ptr(),
            config.lr,
            config.betas.0,
            config.betas.1,
            config.weight_decay,
            config.eps,
            config.amsgrad,
            config.maximize,
            DECOUPLED,
        )
    })
}

pub(super) fn sgd(
    params: &[Tensor],
    grads: &[Tensor],
    buffers: &[Tensor],
    config: SgdConfig,
    first_step: bool,
) -> Result<()> {
    let count = params.len();
    ensure!(
        grads.len() == count && buffers.len() == if config.momentum != 0.0 { count } else { 0 },
        "inconsistent fused SGD tensor lists"
    );
    let [params, grads, buffers] = [params, grads, buffers].map(pointers);
    // The caller builds one gradient and, with momentum, one buffer per parameter.
    check(unsafe {
        trainkit_fused_sgd(
            params.len(),
            params.as_ptr(),
            grads.as_ptr(),
            buffers.as_ptr(),
            config.weight_decay,
            config.momentum,
            config.lr,
            config.dampening,
            config.nesterov,
            config.maximize,
            first_step,
        )
    })
}
