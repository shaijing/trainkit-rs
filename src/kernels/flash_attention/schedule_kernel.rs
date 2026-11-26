//! Stable log-sum-exp reduction over the Split-KV dimension.

use cuda_host::cuda_module;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineProblem {
    pub(crate) partial_o_strides: [u64; 4],
    pub(crate) partial_lse_strides: [u64; 4],
    pub(crate) output_strides: [u64; 3],
    pub(crate) q_len: u32,
    pub(crate) heads: u32,
    pub(crate) dim: u32,
    pub(crate) splits: u32,
    pub(crate) dtype: u32,
}

// SAFETY: The C-layout descriptor contains only scalar values.
unsafe impl cuda_core::DeviceCopy for CombineProblem {}

#[cuda_module]
pub mod kernels {
    use super::super::metadata::{ForwardProblem, Sequence};
    use super::super::schedule::{ForwardSchedule, MAX_SPLITS};
    use super::CombineProblem;

    use cuda_device::convert::{cvt_bf16x2_f32, cvt_f16x2_f32};
    use cuda_device::float::{ex2_approx_f32, fma_rn_f32, lg2_approx_f32};
    use cuda_device::{SharedArray, kernel, launch_bounds, launch_contract, thread, warp};

    const THREADS: usize = 128;
    const WEIGHTS: usize = MAX_SPLITS as usize;
    const FP32: u32 = 2;

    /// The first warp prepares relative split weights. The CTA then
    /// streams its adjacent channels, so reads of each partial are coalesced.
    #[inline(always)]
    unsafe fn combine_row(
        partial_output: *const f32,
        partial_output_split_stride: usize,
        partial_lse: *const f32,
        partial_lse_split_stride: usize,
        output: *mut u16,
        output_f32: *mut f32,
        lse: *mut f32,
        splits: usize,
        dim: usize,
        dtype: u32,
        weights: *mut f32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        if tid < 32 {
            let mut split = tid;
            let mut largest = f32::NEG_INFINITY;
            while split < splits {
                let x = unsafe { *partial_lse.add(split * partial_lse_split_stride) };
                largest = largest.max(x);
                split += 32;
            }
            largest = warp::reduce_max_f32(largest);
            let baseline = if largest == f32::NEG_INFINITY {
                0.0
            } else {
                largest
            };
            split = tid;
            let mut sum = 0.0;
            while split < splits {
                let x = unsafe { *partial_lse.add(split * partial_lse_split_stride) };
                let weight = ex2_approx_f32((x - baseline) * core::f32::consts::LOG2_E);
                unsafe { *weights.add(split) = weight };
                sum += weight;
                split += 32;
            }
            sum = warp::reduce_sum_f32(sum);
            if tid == 0 {
                let inv_sum = if sum == 0.0 || sum.is_nan() {
                    0.0
                } else {
                    sum.recip()
                };
                let result_lse = largest + lg2_approx_f32(sum) * core::f32::consts::LN_2;
                unsafe {
                    *weights.add(WEIGHTS) = inv_sum;
                    *lse = result_lse;
                }
            }
        }
        thread::sync_threads();

        let inv_sum = unsafe { *weights.add(WEIGHTS) };
        let mut col = tid;
        while col < dim {
            let mut value = 0.0_f32;
            if inv_sum != 0.0 {
                for split in 0..splits {
                    let weight = unsafe { *weights.add(split) };
                    if weight != 0.0 {
                        let v = unsafe {
                            *partial_output.add(split * partial_output_split_stride + col)
                        };
                        value = fma_rn_f32(weight, v, value);
                    }
                }
                value *= inv_sum;
            }
            unsafe {
                if dtype == FP32 {
                    *output_f32.add(col) = value;
                } else {
                    let pair = if dtype == 0 {
                        cvt_f16x2_f32(value, 0.0)
                    } else {
                        cvt_bf16x2_f32(value, 0.0)
                    };
                    *output.add(col) = pair as u16;
                }
            }
            col += THREADS;
        }
    }

    /// # Safety
    ///
    /// Descriptors and pointers must come from the matching forward plan.
    /// The forward must have produced every active row's effective partials
    /// and ordered those writes before combine on the same CUDA stream.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1))]
    pub unsafe fn combine_forward(
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        schedule: *const ForwardSchedule,
        output: *mut u16,
        lse: *mut f32,
    ) {
        static mut RELATIVE_WEIGHTS: SharedArray<f32, { WEIGHTS + 1 }> = SharedArray::UNINIT;
        let batch = thread::blockIdx_z();
        let row = thread::blockIdx_x();
        unsafe {
            let p = &*problem;
            let seq = &*sequences.add(batch as usize);
            let s = &*schedule;
            let q = row % p.max_seqlen_q;
            let head = row / p.max_seqlen_q;
            if q >= seq.q_len {
                return;
            }
            let lse_index = p.lse_offset(seq, batch, q, head);
            let o_index = p.o_offset(seq, batch, q, head);
            let dim = p.head_dim as usize;
            let effective_splits = *(s.split_counts as *const u32).add(batch as usize);
            let weights = SharedArray::as_raw_mut_ptr(&raw mut RELATIVE_WEIGHTS);
            combine_row(
                (s.partial_output as *const f32).add(lse_index * dim),
                s.lse_elements as usize * dim,
                (s.partial_lse as *const f32).add(lse_index),
                s.lse_elements as usize,
                output.add(o_index),
                core::ptr::null_mut(),
                lse.add(lse_index),
                effective_splits as usize,
                dim,
                p.dtype,
                weights,
            );
        }
    }

    /// # Safety
    ///
    /// Tensors must have the layouts checked by the standalone combine API.
    /// Dtype selects which output pointer is required, and the LSE and
    /// output writes must be disjoint from all inputs and from one another.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1))]
    pub unsafe fn combine_dense(
        partial_output: *const f32,
        partial_lse: *const f32,
        output: *mut u16,
        output_f32: *mut f32,
        lse: *mut f32,
        problem: *const CombineProblem,
    ) {
        static mut RELATIVE_WEIGHTS: SharedArray<f32, { WEIGHTS + 1 }> = SharedArray::UNINIT;
        let index = thread::blockIdx_x() as usize;
        unsafe {
            let p = &*problem;
            let q_len = p.q_len as usize;
            let heads = p.heads as usize;
            let q = index % q_len;
            let head = index / q_len % heads;
            let batch = index / q_len / heads;
            let o_s = p.partial_o_strides;
            let l_s = p.partial_lse_strides;
            let out_s = p.output_strides;
            let di = batch * out_s[0] as usize + q * out_s[1] as usize + head * out_s[2] as usize;
            let oi = batch * o_s[1] as usize + q * o_s[2] as usize + head * o_s[3] as usize;
            let li = batch * l_s[1] as usize + q * l_s[2] as usize + head * l_s[3] as usize;
            let weights = SharedArray::as_raw_mut_ptr(&raw mut RELATIVE_WEIGHTS);
            combine_row(
                partial_output.add(oi),
                o_s[0] as usize,
                partial_lse.add(li),
                l_s[0] as usize,
                if p.dtype == FP32 {
                    core::ptr::null_mut()
                } else {
                    output.add(di)
                },
                if p.dtype == FP32 {
                    output_f32.add(di)
                } else {
                    core::ptr::null_mut()
                },
                lse.add(index),
                p.splits as usize,
                p.dim as usize,
                p.dtype,
                weights,
            );
        }
    }
}
