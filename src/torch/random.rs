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
    fn trainkit_generator_randperm(
        generator: *const c_void,
        n: i64,
        write_out: bool,
        out: *mut c_void,
    ) -> *const c_char;
    fn trainkit_generator_like(
        generator: *const c_void,
        input: *const c_void,
        normal: bool,
        write_out: bool,
        out: *mut c_void,
    ) -> *const c_char;
    fn trainkit_generator_float_out(
        generator: *const c_void,
        dims: *const i64,
        count: usize,
        normal: bool,
        out: *mut c_void,
    ) -> *const c_char;
    fn trainkit_generator_randint_out(
        generator: *const c_void,
        dims: *const i64,
        count: usize,
        has_low: bool,
        low: i64,
        high: i64,
        out: *mut c_void,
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

    /// Returns an int64 permutation of `0..n` on the generator's device.
    pub fn randperm(&mut self, n: i64) -> Result<Tensor> {
        let mut out = Tensor::new();
        self.randperm_into(n, false, &mut out)?;
        Ok(out)
    }

    /// Writes a permutation to `out`. LibTorch validates its dtype and
    /// resizes it to `[n]` when necessary.
    pub fn randperm_out(&mut self, n: i64, out: &mut Tensor) -> Result<()> {
        self.randperm_into(n, true, out)
    }

    fn randperm_into(&mut self, n: i64, write_out: bool, out: &mut Tensor) -> Result<()> {
        check(unsafe {
            trainkit_generator_randperm(self.handle.as_ptr(), n, write_out, out.as_mut_ptr().cast())
        })
    }

    /// Samples uniformly with the input's shape, dtype, layout and device.
    pub fn rand_like(&mut self, input: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::new();
        self.like_into(input, false, false, &mut out)?;
        Ok(out)
    }

    /// Samples a standard normal with the input's shape, dtype, layout and device.
    pub fn randn_like(&mut self, input: &Tensor) -> Result<Tensor> {
        let mut out = Tensor::new();
        self.like_into(input, true, false, &mut out)?;
        Ok(out)
    }

    /// Writes uniform samples with the input's shape to `out`.
    pub fn rand_like_out(&mut self, input: &Tensor, out: &mut Tensor) -> Result<()> {
        self.like_into(input, false, true, out)
    }

    /// Writes standard normal samples with the input's shape to `out`.
    pub fn randn_like_out(&mut self, input: &Tensor, out: &mut Tensor) -> Result<()> {
        self.like_into(input, true, true, out)
    }

    fn like_into(
        &mut self,
        input: &Tensor,
        normal: bool,
        write_out: bool,
        out: &mut Tensor,
    ) -> Result<()> {
        check(unsafe {
            trainkit_generator_like(
                self.handle.as_ptr(),
                input.as_ptr().cast(),
                normal,
                write_out,
                out.as_mut_ptr().cast(),
            )
        })
    }

    /// Writes uniform samples in `[0, 1)`, resizing `out` if needed.
    pub fn rand_out(&mut self, shape: &[i64], out: &mut Tensor) -> Result<()> {
        self.float_out(shape, false, out)
    }

    /// Writes standard normal samples, resizing `out` if needed.
    pub fn randn_out(&mut self, shape: &[i64], out: &mut Tensor) -> Result<()> {
        self.float_out(shape, true, out)
    }

    fn float_out(&mut self, shape: &[i64], normal: bool, out: &mut Tensor) -> Result<()> {
        check(unsafe {
            trainkit_generator_float_out(
                self.handle.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                normal,
                out.as_mut_ptr().cast(),
            )
        })
    }

    /// Writes samples in `[low, high)`, resizing `out` if needed.
    pub fn randint_out(
        &mut self,
        low: i64,
        high: i64,
        shape: &[i64],
        out: &mut Tensor,
    ) -> Result<()> {
        self.randint_into(Some(low), high, shape, out)
    }

    /// Writes samples in `[0, high)`, resizing `out` if needed.
    pub fn randint_high_out(&mut self, high: i64, shape: &[i64], out: &mut Tensor) -> Result<()> {
        self.randint_into(None, high, shape, out)
    }

    fn randint_into(
        &mut self,
        low: Option<i64>,
        high: i64,
        shape: &[i64],
        out: &mut Tensor,
    ) -> Result<()> {
        check(unsafe {
            trainkit_generator_randint_out(
                self.handle.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                low.is_some(),
                low.unwrap_or_default(),
                high,
                out.as_mut_ptr().cast(),
            )
        })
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

    #[test]
    fn generator_factories_and_out_variants_replay_on_each_device() -> Result<()> {
        check_factories(Device::Cpu)?;
        if tch::Cuda::is_available() {
            check_factories(Device::Cuda(0))?;
        }
        Ok(())
    }

    fn check_factories(device: Device) -> Result<()> {
        let mut rng = Generator::new(device, 42)?;
        let mut replay = Generator::new(device, 42)?;
        let template = Tensor::f_empty([3, 5], (Kind::Double, device))?.f_transpose(0, 1)?;
        let uniform = rng.rand_like(&template)?;
        let normal = rng.randn_like(&template)?;
        for sample in [&uniform, &normal] {
            assert_eq!(sample.device(), device);
            assert_eq!(sample.kind(), Kind::Double);
            assert_eq!(sample.size(), template.size());
            assert_eq!(sample.stride(), template.stride());
        }

        let mut out = template.f_empty_like()?;
        let storage = out.data_ptr();
        replay.rand_like_out(&template, &mut out)?;
        assert_eq!(out.data_ptr(), storage);
        assert!(out.f_equal(&uniform)?);
        replay.randn_like_out(&template, &mut out)?;
        assert_eq!(out.data_ptr(), storage);
        assert!(out.f_equal(&normal)?);

        let permutation = rng.randperm(17)?;
        assert_eq!(permutation.kind(), Kind::Int64);
        let (sorted, _) = permutation.f_sort(0, false)?;
        assert!(sorted.f_equal(&Tensor::f_arange(17, (Kind::Int64, device))?)?);
        let mut out = Tensor::f_empty([0], (Kind::Int64, device))?;
        replay.randperm_out(17, &mut out)?;
        assert!(out.f_equal(&permutation)?);
        assert_eq!(rng.randperm(0)?.size(), [0]);
        let mut empty = Tensor::f_empty([0], (Kind::Int64, device))?;
        replay.randperm_out(0, &mut empty)?;

        let mut float_out = Tensor::f_empty([0], (Kind::Float, device))?;
        replay.rand_out(&[17], &mut float_out)?;
        assert!(float_out.f_equal(&rng.rand(&[17], Kind::Float)?)?);
        replay.randn_out(&[17], &mut float_out)?;
        assert!(float_out.f_equal(&rng.randn(&[17], Kind::Float)?)?);
        replay.randint_out(-5, 3, &[17], &mut out)?;
        assert!(out.f_equal(&rng.randint(-5, 3, &[17])?)?);
        replay.randint_high_out(11, &[17], &mut out)?;
        assert!(out.f_equal(&rng.randint(0, 11, &[17])?)?);
        assert!(rng.get_state()?.f_equal(&replay.get_state()?)?);

        if device != Device::Cpu {
            let mut other = Tensor::f_empty([0], (Kind::Float, Device::Cpu))?;
            let saved = rng.get_state()?;
            assert!(rng.rand_out(&[17], &mut other).is_err());
            assert_eq!(other.size(), [0]);
            assert!(saved.f_equal(&rng.get_state()?)?);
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
