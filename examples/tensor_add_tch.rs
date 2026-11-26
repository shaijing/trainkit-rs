use std::{ffi::c_void, ptr};

use anyhow::{Result, ensure};
use cuda_core::{CudaContext, launch_kernel_on_stream};
use tch::{Cuda, Device, Kind, Tensor};

#[path = "common/tensor_add_kernel.rs"]
mod tensor_add_kernel;

use tensor_add_kernel::kernels;

fn main() -> Result<()> {
    const SHAPE: [i64; 3] = [3, 5, 33];
    const BLOCK_SIZE: u32 = 256;
    const DEVICE: usize = 0;

    ensure!(Cuda::is_available(), "LibTorch CUDA is unavailable");
    let options = (Kind::Float, Device::Cuda(DEVICE));
    let lhs = Tensor::arange(SHAPE.iter().product::<i64>(), options).view(SHAPE);
    let rhs = &lhs * -0.5;
    let output = Tensor::empty_like(&lhs);
    let len = lhs.numel();
    let blocks = u32::try_from(len)?.div_ceil(BLOCK_SIZE);

    // Drain LibTorch's work before accessing its allocations from Oxide.
    Cuda::synchronize(DEVICE as i64);
    let ctx = CudaContext::new(DEVICE)?;
    let stream = ctx.new_stream()?;
    // SAFETY: cargo oxide embeds this example's own device module.
    let module = unsafe { kernels::load(&ctx)? };
    let add = module.as_cuda_module().load_function("tensor_add")?;

    // Oxide lowers each slice parameter to two ABI arguments: pointer and length.
    let lhs_ptr = lhs.data_ptr();
    let rhs_ptr = rhs.data_ptr();
    let output_ptr = output.data_ptr();
    let mut args: [*mut c_void; 6] = [
        ptr::from_ref(&lhs_ptr).cast_mut().cast(),
        ptr::from_ref(&len).cast_mut().cast(),
        ptr::from_ref(&rhs_ptr).cast_mut().cast(),
        ptr::from_ref(&len).cast_mut().cast(),
        ptr::from_ref(&output_ptr).cast_mut().cast(),
        ptr::from_ref(&len).cast_mut().cast(),
    ];

    // SAFETY: the three tensors are live, contiguous CUDA f32 buffers of the
    // same length on device 0's primary context. The output has separate
    // storage. The 1D launch uses the kernel's required block size, and the
    // stream is synchronized before LibTorch reads or releases the storage.
    unsafe {
        launch_kernel_on_stream(
            &add,
            (blocks, 1, 1),
            (BLOCK_SIZE, 1, 1),
            0,
            &stream,
            &mut args,
        )?;
    }
    stream.synchronize()?;

    ensure!(
        output.equal(&(&lhs + &rhs)),
        "Oxide and LibTorch results differ"
    );
    println!("Oxide added tch CUDA tensors {SHAPE:?}: all {len} elements match LibTorch.");
    Ok(())
}
