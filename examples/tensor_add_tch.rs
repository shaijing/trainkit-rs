use std::{ffi::c_void, ptr};

use anyhow::{Result, ensure};
use cuda_core::{CudaContext, CudaStream, launch_kernel_on_stream, module::Function};
use tch::{Cuda, Device, Kind, Tensor};

#[path = "common/tensor_add_kernel.rs"]
mod tensor_add_kernel;

use tensor_add_kernel::kernels;

fn main() -> Result<()> {
    const BLOCK_SIZE: u32 = 256;
    const DEVICE: usize = 0;

    ensure!(Cuda::is_available(), "LibTorch CUDA is unavailable");
    // This example and LibTorch both use stream zero on the main thread.
    let ctx = CudaContext::new(DEVICE)?;
    let stream = ctx.default_stream();
    // SAFETY: cargo oxide embeds this example's own device module.
    let module = unsafe { kernels::load(&ctx)? };
    let add = module.as_cuda_module().load_function("tensor_add")?;

    if std::env::args().any(|arg| arg == "--bench") {
        println!("elements      Oxide (µs)    tch add_out (µs)   tch add (µs)");
        for (shape, iterations) in [
            ([3, 5, 33], 2_000),
            ([32, 128, 256], 300),
            ([64, 256, 1024], 100),
        ] {
            compare_add(shape, &stream, &add, DEVICE, BLOCK_SIZE, Some(iterations))?;
        }
    } else {
        compare_add([3, 5, 33], &stream, &add, DEVICE, BLOCK_SIZE, None)?;
    }
    Ok(())
}

fn compare_add(
    shape: [i64; 3],
    stream: &CudaStream,
    add: &Function,
    device: usize,
    block_size: u32,
    iterations: Option<usize>,
) -> Result<()> {
    let options = (Kind::Float, Device::Cuda(device));
    let lhs = Tensor::arange(shape.iter().product::<i64>(), options).view(shape);
    let rhs = &lhs * -0.5;
    let output = Tensor::empty_like(&lhs);
    let len = lhs.numel();
    let blocks = u32::try_from(len)?.div_ceil(block_size);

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

    let mut oxide = || -> Result<()> {
        // SAFETY: these live, contiguous CUDA f32 tensors have equal lengths
        // and separate output storage. Both APIs use the primary context and
        // default stream. The 1D launch satisfies the kernel's block contract.
        unsafe {
            launch_kernel_on_stream(
                add,
                (blocks, 1, 1),
                (block_size, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        Ok(())
    };
    oxide()?;
    ensure!(
        output.f_equal(&lhs.f_add(&rhs)?)?,
        "Oxide and LibTorch results differ"
    );

    if let Some(iterations) = iterations {
        let mut tch_out = || -> Result<()> {
            let _ = lhs.f_add_out(&output, &rhs)?;
            Ok(())
        };
        let mut tch_add = || -> Result<()> {
            let _ = lhs.f_add(&rhs)?;
            Ok(())
        };
        let times = benchmark(stream, iterations, [&mut oxide, &mut tch_out, &mut tch_add])?;
        println!(
            "{len:>8} {:>15.3} {:>19.3} {:>14.3}",
            times[0], times[1], times[2]
        );
    } else {
        println!("Oxide added tch CUDA tensors {shape:?}: all {len} elements match LibTorch.");
    }
    Ok(())
}

fn benchmark(
    stream: &CudaStream,
    iterations: usize,
    mut operations: [&mut dyn FnMut() -> Result<()>; 3],
) -> Result<[f32; 3]> {
    const TRIALS: usize = 9;
    let start = stream.context().new_event()?;
    let stop = stream.context().new_event()?;
    let mut samples = [[0.0; TRIALS]; 3];

    for operation in operations.iter_mut() {
        for _ in 0..iterations.min(100) {
            operation()?;
        }
    }
    stream.synchronize()?;

    for trial in 0..TRIALS {
        for offset in 0..operations.len() {
            // Rotate order so every operation runs equally often in each position.
            let index = (trial + offset) % operations.len();
            start.record(stream)?;
            for _ in 0..iterations {
                operations[index]()?;
            }
            stop.record(stream)?;
            stop.synchronize()?;
            samples[index][trial] = start.elapsed_time(&stop)? * 1_000.0 / iterations as f32;
        }
    }

    Ok(samples.map(|mut times| {
        times.sort_unstable_by(f32::total_cmp);
        times[TRIALS / 2]
    }))
}
