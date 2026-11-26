use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};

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
