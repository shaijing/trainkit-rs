//! Process-wide LibTorch backend settings.
//!
//! Make changes during single-threaded initialization or while all LibTorch
//! callers are quiescent. LibTorch operations can read these settings directly.

use std::ffi::{CStr, c_char};

use anyhow::{Result, bail, ensure};

unsafe extern "C" {
    fn trainkit_deterministic_algorithms() -> u8;
    fn trainkit_set_deterministic_algorithms(mode: u8);
    fn trainkit_float32_matmul_precision() -> u8;
    fn trainkit_set_float32_matmul_precision(precision: u8) -> *const c_char;
    fn trainkit_sdp_backend_enabled(backend: u8) -> bool;
    fn trainkit_set_sdp_backend_enabled(backend: u8, enabled: bool);
    fn trainkit_sdp_fa3_enabled() -> bool;
    fn trainkit_set_sdp_fa3_enabled(enabled: bool);
    fn trainkit_sdp_priority(out: *mut u8) -> *const c_char;
    fn trainkit_set_sdp_priority(order: *const u8) -> *const c_char;
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge owns this string in thread-local storage.
        bail!(
            "LibTorch backends: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

/// Policy for operations without a deterministic implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DeterministicAlgorithms {
    Off = 0,
    Warn = 1,
    Error = 2,
}

pub fn deterministic_algorithms() -> DeterministicAlgorithms {
    match unsafe { trainkit_deterministic_algorithms() } {
        0 => DeterministicAlgorithms::Off,
        1 => DeterministicAlgorithms::Warn,
        2 => DeterministicAlgorithms::Error,
        _ => unreachable!("unknown LibTorch determinism policy"),
    }
}

/// Sets the process-wide policy for deterministic algorithms.
///
/// # Safety
///
/// The caller must synchronize this change with all LibTorch calls on other
/// threads, including operations that implicitly read this setting.
pub unsafe fn set_deterministic_algorithms(mode: DeterministicAlgorithms) {
    unsafe { trainkit_set_deterministic_algorithms(mode as u8) }
}

/// Internal precision policy for float32 matrix multiplications.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Float32MatmulPrecision {
    Highest = 0,
    High = 1,
    Medium = 2,
}

pub fn float32_matmul_precision() -> Float32MatmulPrecision {
    match unsafe { trainkit_float32_matmul_precision() } {
        0 => Float32MatmulPrecision::Highest,
        1 => Float32MatmulPrecision::High,
        2 => Float32MatmulPrecision::Medium,
        _ => unreachable!("unknown LibTorch matmul precision"),
    }
}

/// Sets LibTorch's process-wide float32 matmul precision policy. The
/// available internal precisions depend on the selected device and backend.
///
/// # Safety
///
/// The caller must synchronize this change with all LibTorch calls on other
/// threads, including operations that implicitly read this setting.
pub unsafe fn set_float32_matmul_precision(precision: Float32MatmulPrecision) -> Result<()> {
    check(unsafe { trainkit_set_float32_matmul_precision(precision as u8) })
}

/// A backend selectable by LibTorch scaled dot-product attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SdpBackend {
    Math = 0,
    FlashAttention = 1,
    EfficientAttention = 2,
    CudnnAttention = 3,
    Overrideable = 4,
}

impl SdpBackend {
    pub const ALL: [Self; 5] = [
        Self::Math,
        Self::FlashAttention,
        Self::EfficientAttention,
        Self::CudnnAttention,
        Self::Overrideable,
    ];

    /// Reports whether this backend is permitted. Actual selection also
    /// depends on the device and inputs.
    pub fn is_enabled(self) -> bool {
        unsafe { trainkit_sdp_backend_enabled(self as u8) }
    }

    /// Enables or disables this backend process-wide.
    ///
    /// # Safety
    ///
    /// The caller must synchronize this change with all LibTorch calls on
    /// other threads, including attention operations and backend queries.
    pub unsafe fn set_enabled(self, enabled: bool) {
        unsafe { trainkit_set_sdp_backend_enabled(self as u8, enabled) }
    }
}

/// Returns the SDPA priority order, highest priority first.
pub fn sdp_priority_order() -> Result<[SdpBackend; 5]> {
    let mut order = [0u8; SdpBackend::ALL.len()];
    check(unsafe { trainkit_sdp_priority(order.as_mut_ptr()) })?;
    Ok(order.map(|backend| SdpBackend::ALL[usize::from(backend)]))
}

/// Sets the SDPA priority order, highest priority first. Include each backend
/// once, even if disabled. The order applies where LibTorch honors priorities.
///
/// # Safety
///
/// The caller must synchronize this change with all LibTorch calls on
/// other threads, including attention operations and backend queries.
pub unsafe fn set_sdp_priority_order(order: [SdpBackend; 5]) -> Result<()> {
    let mut seen = [false; SdpBackend::ALL.len()];
    for backend in order {
        ensure!(
            !std::mem::replace(&mut seen[backend as usize], true),
            "duplicate SDPA backend in priority order: {backend:?}"
        );
    }
    let order = order.map(|backend| backend as u8);
    check(unsafe { trainkit_set_sdp_priority(order.as_ptr()) })
}

/// Returns the FlashAttention 3 switch within the FlashAttention backend.
pub fn sdp_fa3_enabled() -> bool {
    unsafe { trainkit_sdp_fa3_enabled() }
}

/// Sets the process-wide FlashAttention 3 switch.
///
/// # Safety
///
/// The caller must synchronize this change with all LibTorch calls on
/// other threads, including attention operations and backend queries.
pub unsafe fn set_sdp_fa3_enabled(enabled: bool) {
    unsafe { trainkit_set_sdp_fa3_enabled(enabled) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use tch::{Device, Kind, Tensor};

    #[test]
    fn settings_round_trip_and_control_sdpa() -> Result<()> {
        const CHILD: &str = "TRAINKIT_TEST_BACKEND_SETTINGS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Isolate process-global writes from parallel LibTorch tests.
            let module = module_path!().split_once("::").unwrap().1;
            let output = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    &format!("{module}::settings_round_trip_and_control_sdpa"),
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "backend settings subprocess failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        // SAFETY: Only this test runs in the subprocess, and settings are
        // changed between synchronous calls.
        unsafe {
            for mode in [
                DeterministicAlgorithms::Warn,
                DeterministicAlgorithms::Error,
                DeterministicAlgorithms::Off,
            ] {
                set_deterministic_algorithms(mode);
                assert_eq!(deterministic_algorithms(), mode);
            }
            for precision in [
                Float32MatmulPrecision::High,
                Float32MatmulPrecision::Medium,
                Float32MatmulPrecision::Highest,
            ] {
                set_float32_matmul_precision(precision)?;
                assert_eq!(float32_matmul_precision(), precision);
            }
            let fa3 = !sdp_fa3_enabled();
            set_sdp_fa3_enabled(fa3);
            assert_eq!(sdp_fa3_enabled(), fa3);
            let mut order = sdp_priority_order()?;
            order.reverse();
            set_sdp_priority_order(order)?;
            assert_eq!(sdp_priority_order()?, order);
            assert!(set_sdp_priority_order([SdpBackend::Math; 5]).is_err());
            assert_eq!(sdp_priority_order()?, order);

            for backend in SdpBackend::ALL {
                backend.set_enabled(backend == SdpBackend::Math);
                assert_eq!(backend.is_enabled(), backend == SdpBackend::Math);
            }
            let input = Tensor::f_ones([1, 1, 2, 4], (Kind::Float, Device::Cpu))?;
            let attention = || {
                Tensor::f_scaled_dot_product_attention::<&Tensor>(
                    &input, &input, &input, None, 0.0, false, None, false,
                )
            };
            assert!(attention()?.f_equal(&input)?);
            SdpBackend::Math.set_enabled(false);
            assert!(attention().is_err());
        }
        Ok(())
    }
}
