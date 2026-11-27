//! Explicit CPU and CUDA random number generators.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{self, NonNull};

use anyhow::{Result, bail};
use tch::{Device, Kind, Tensor};

unsafe extern "C" {
    fn trainkit_generator_new(
        ordinal: i32,
        use_default: bool,
        seed: u64,
        out: *mut *mut c_void,
    ) -> *const c_char;
    fn trainkit_generator_drop(generator: *mut c_void);
    fn trainkit_generator_seed(generator: *mut c_void, seed: u64) -> *const c_char;
    fn trainkit_generator_get_state(generator: *mut c_void, out: *mut c_void) -> *const c_char;
    fn trainkit_generator_set_state(generator: *mut c_void, state: *const c_void) -> *const c_char;
    fn trainkit_generator_fill(
        generator: *const c_void,
        out: *mut c_void,
        normal: bool,
        a: f64,
        b: f64,
    ) -> *const c_char;
    fn trainkit_generator_random(
        generator: *const c_void,
        out: *mut c_void,
        low: i64,
        high: i64,
    ) -> *const c_char;
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        bail!(
            "LibTorch RNG: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

/// A handle to a LibTorch generator on a particular device.
#[derive(Debug)]
pub struct Generator {
    handle: NonNull<c_void>,
    device: Device,
}

impl Generator {
    /// Creates an independent random stream initialized to `seed`.
    pub fn new(device: Device, seed: u64) -> Result<Self> {
        Self::open(device, false, seed)
    }

    /// Returns a handle to the device's shared default generator.
    ///
    /// State changes affect ordinary LibTorch sampling on this device. For a
    /// reproducible checkpoint, take or restore state between training steps
    /// while other callers are not consuming the same random stream.
    pub fn default_for_device(device: Device) -> Result<Self> {
        Self::open(device, true, 0)
    }

    fn open(device: Device, use_default: bool, seed: u64) -> Result<Self> {
        let ordinal = match device {
            Device::Cpu => -1,
            Device::Cuda(index) => i32::try_from(index)?,
            _ => bail!("Generator requires CPU or CUDA, got {device:?}"),
        };
        let mut handle = ptr::null_mut();
        check(unsafe { trainkit_generator_new(ordinal, use_default, seed, &mut handle) })?;
        Ok(Self {
            handle: NonNull::new(handle).expect("successful generator creation returned null"),
            device,
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Resets this generator's stream to the given seed.
    pub fn manual_seed(&mut self, seed: u64) -> Result<()> {
        check(unsafe { trainkit_generator_seed(self.handle.as_ptr(), seed) })
    }

    /// Returns a CPU byte tensor containing LibTorch's opaque RNG state.
    pub fn get_state(&self) -> Result<Tensor> {
        let mut out = Tensor::new();
        check(unsafe {
            trainkit_generator_get_state(self.handle.as_ptr(), out.as_mut_ptr().cast())
        })?;
        Ok(out)
    }

    /// Restores a state tensor obtained from a compatible generator backend.
    ///
    /// # Safety
    ///
    /// The tensor must contain intact bytes from `get_state` for the same
    /// backend and a compatible LibTorch version. Keep it immutable during
    /// the call. ATen reads the bytes as internal generator state.
    pub unsafe fn set_state(&mut self, state: &Tensor) -> Result<()> {
        check(unsafe { trainkit_generator_set_state(self.handle.as_ptr(), state.as_ptr().cast()) })
    }

    /// Fills a tensor on this generator's device with samples from `[low, high)`.
    pub fn uniform_(&mut self, tensor: &mut Tensor, low: f64, high: f64) -> Result<()> {
        check(unsafe {
            trainkit_generator_fill(
                self.handle.as_ptr(),
                tensor.as_mut_ptr().cast(),
                false,
                low,
                high,
            )
        })
    }

    /// Fills a tensor on this generator's device with normally distributed samples.
    pub fn normal_(&mut self, tensor: &mut Tensor, mean: f64, std: f64) -> Result<()> {
        check(unsafe {
            trainkit_generator_fill(
                self.handle.as_ptr(),
                tensor.as_mut_ptr().cast(),
                true,
                mean,
                std,
            )
        })
    }

    pub fn rand(&mut self, shape: &[i64], kind: Kind) -> Result<Tensor> {
        let mut out = Tensor::f_empty(shape, (kind, self.device))?;
        self.uniform_(&mut out, 0.0, 1.0)?;
        Ok(out)
    }

    pub fn randn(&mut self, shape: &[i64], kind: Kind) -> Result<Tensor> {
        let mut out = Tensor::f_empty(shape, (kind, self.device))?;
        self.normal_(&mut out, 0.0, 1.0)?;
        Ok(out)
    }

    /// Samples int64 values in `[low, high)`.
    pub fn randint(&mut self, low: i64, high: i64, shape: &[i64]) -> Result<Tensor> {
        let mut out = Tensor::f_empty(shape, (Kind::Int64, self.device))?;
        check(unsafe {
            trainkit_generator_random(self.handle.as_ptr(), out.as_mut_ptr().cast(), low, high)
        })?;
        Ok(out)
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        unsafe { trainkit_generator_drop(self.handle.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_generators_replay_saved_state() -> Result<()> {
        check_replay(Device::Cpu)?;
        if tch::Cuda::is_available() {
            check_replay(Device::Cuda(0))?;
        }
        Ok(())
    }

    fn check_replay(device: Device) -> Result<()> {
        let mut generator = Generator::new(device, u64::MAX)?;
        let mut independent = Generator::new(device, u64::MAX)?;
        let initial = generator.get_state()?;
        assert_eq!(initial.device(), Device::Cpu);
        assert_eq!(initial.kind(), Kind::Uint8);
        let first = generator.rand(&[17], Kind::Float)?;
        assert!(first.f_equal(&independent.rand(&[17], Kind::Float)?)?);
        let saved = generator.get_state()?;
        assert!(!saved.f_equal(&initial)?);

        let normal = generator.randn(&[7], Kind::Double)?;
        let integers = generator.randint(-3, 4, &[11])?;
        // SAFETY: saved is the unmodified state of this generator.
        unsafe { generator.set_state(&saved)? };
        assert!(normal.f_equal(&generator.randn(&[7], Kind::Double)?)?);
        assert!(integers.f_equal(&generator.randint(-3, 4, &[11])?)?);
        generator.manual_seed(u64::MAX)?;
        assert!(first.f_equal(&generator.rand(&[17], Kind::Float)?)?);
        assert_eq!(
            Generator::default_for_device(device)?.get_state()?.kind(),
            Kind::Uint8
        );
        Ok(())
    }
}
