use anyhow::{Result, bail, ensure};
use tch::{Device, Kind};

// These discriminants index the corresponding tables in autocast.cpp.
#[derive(Clone, Copy)]
#[repr(u8)]
enum DeviceType {
    Cpu = 0,
    Cuda = 1,
    Mps = 2,
}

#[repr(u8)]
enum Dtype {
    Fp16 = 0,
    Bf16 = 1,
}

#[link(name = "can_autocast", kind = "static")]
unsafe extern "C" {
    fn can_autocast_enter(
        device: DeviceType,
        dtype: Dtype,
        enabled: bool,
        previous_dtype: &mut i32,
        previously_enabled: &mut bool,
    ) -> bool;
    fn can_autocast_exit(device: DeviceType, previous_dtype: i32, previously_enabled: bool);
}

struct Guard {
    device: DeviceType,
    previous_dtype: i32,
    previously_enabled: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        // The saved values come from LibTorch on this same thread.
        unsafe {
            can_autocast_exit(self.device, self.previous_dtype, self.previously_enabled);
        }
    }
}

/// Runs a closure with thread-local autocast for the given device type and dtype.
///
/// Supported dtypes are `Kind::Half` and `Kind::BFloat16`. CUDA indices share
/// the same autocast state. With `enabled = false`, autocast for the selected
/// device type is suspended inside the closure. The previous state is restored
/// when the closure returns or unwinds.
pub fn autocast<T>(
    device_type: Device,
    dtype: Kind,
    enabled: bool,
    forward: impl FnOnce() -> T,
) -> Result<T> {
    let device = match device_type {
        Device::Cpu => DeviceType::Cpu,
        Device::Cuda(_) => DeviceType::Cuda,
        Device::Mps => DeviceType::Mps,
        Device::Vulkan => bail!("autocast is unavailable for {device_type:?}"),
    };
    let dtype = match dtype {
        Kind::Half => Dtype::Fp16,
        Kind::BFloat16 => Dtype::Bf16,
        _ => bail!("unsupported autocast dtype {dtype:?}, expected Half or BFloat16"),
    };

    let mut previous_dtype = 0;
    let mut previously_enabled = false;
    // The typed arguments select valid entries in the C++ tables.
    let entered = unsafe {
        can_autocast_enter(
            device,
            dtype,
            enabled,
            &mut previous_dtype,
            &mut previously_enabled,
        )
    };
    ensure!(entered, "autocast is unavailable for {device_type:?}");
    let _guard = Guard {
        device,
        previous_dtype,
        previously_enabled,
    };
    Ok(forward())
}

/// Runs a closure in a CUDA BF16 autocast scope.
pub fn cuda_bf16<T>(enabled: bool, forward: impl FnOnce() -> T) -> T {
    autocast(Device::Cuda(0), Kind::BFloat16, enabled, forward)
        .expect("LibTorch supports CUDA autocast")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Tensor;

    #[test]
    fn cpu_autocast_restores_nested_state() -> Result<()> {
        let input = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
        let matmul_kind = || input.matmul(&input).kind();

        autocast(Device::Cpu, Kind::BFloat16, true, || -> Result<()> {
            assert_eq!(matmul_kind(), Kind::BFloat16);
            assert_eq!(
                autocast(Device::Cpu, Kind::Half, true, matmul_kind)?,
                Kind::Half
            );
            assert_eq!(
                autocast(Device::Cpu, Kind::Half, false, matmul_kind)?,
                Kind::Float
            );
            assert_eq!(matmul_kind(), Kind::BFloat16);
            Ok(())
        })??;
        assert_eq!(matmul_kind(), Kind::Float);
        Ok(())
    }

    #[test]
    fn cpu_autocast_restores_state_after_unwind() {
        let result = std::panic::catch_unwind(|| {
            autocast(Device::Cpu, Kind::Half, true, || panic!("forward failed"))
        });
        assert!(result.is_err());

        let input = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
        assert_eq!(input.matmul(&input).kind(), Kind::Float);
    }

    #[test]
    fn cuda_autocast_is_independent_of_cpu() -> Result<()> {
        if !tch::Cuda::is_available() {
            return Ok(());
        }

        let device = Device::Cuda(0);
        let gpu = Tensor::ones([4, 4], (Kind::Float, device));
        let cpu = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
        autocast(Device::Cpu, Kind::BFloat16, true, || -> Result<()> {
            autocast(device, Kind::Half, true, || {
                assert_eq!(gpu.matmul(&gpu).kind(), Kind::Half);
                assert_eq!(cpu.matmul(&cpu).kind(), Kind::BFloat16);
            })?;
            assert_eq!(gpu.matmul(&gpu).kind(), Kind::Float);
            assert_eq!(cpu.matmul(&cpu).kind(), Kind::BFloat16);
            Ok(())
        })??;
        Ok(())
    }
}
