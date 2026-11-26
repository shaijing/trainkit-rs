use anyhow::{Result, ensure};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn tensor_add(lhs: &[f32], rhs: &[f32], mut output: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(value) = output.get_mut(idx) {
            *value = lhs[i] + rhs[i];
        }
    }
}

fn main() -> Result<()> {
    const SHAPE: [usize; 3] = [3, 5, 33];
    const BLOCK_SIZE: u32 = 256;
    let len = SHAPE.into_iter().product::<usize>();

    // Row-major tensors of the same shape can be added as flat slices.
    let lhs: Vec<f32> = (0..len).map(|i| i as f32).collect();
    let rhs: Vec<f32> = (0..len).map(|i| i as f32 * -0.5).collect();

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let lhs_dev = DeviceBuffer::from_host(&stream, &lhs)?;
    let rhs_dev = DeviceBuffer::from_host(&stream, &rhs)?;
    let mut output_dev = DeviceBuffer::<f32>::zeroed(&stream, len)?;

    // SAFETY: cargo oxide builds and embeds the device bundle for this module.
    let module = unsafe { kernels::load(&ctx)? };
    let grid_size = u32::try_from(len)?.div_ceil(BLOCK_SIZE);
    let launch = module.prepare_tensor_add(LaunchConfig1D::new(grid_size, BLOCK_SIZE, 0))?;
    module.tensor_add(&stream, &launch, &lhs_dev, &rhs_dev, &mut output_dev)?;

    let output = output_dev.to_host_vec(&stream)?;
    for (i, (&result, (&a, &b))) in output.iter().zip(lhs.iter().zip(&rhs)).enumerate() {
        let expected = a + b;
        ensure!(
            result == expected,
            "element {i}: expected {expected}, got {result}"
        );
    }

    println!("Tensor addition {SHAPE:?} passed for all {len} elements.");
    Ok(())
}
