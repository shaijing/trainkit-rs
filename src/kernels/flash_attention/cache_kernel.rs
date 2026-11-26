use cuda_host::cuda_module;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CacheSequence {
    pub old_key_len: u32,
    pub new_start: u32,
    pub new_len: u32,
    pub rotary_start: u32,
}

// SAFETY: All fields are plain integers and zero is a valid representation.
unsafe impl cuda_core::DeviceCopy for CacheSequence {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CacheTransform {
    pub query_strides: [u64; 3],
    pub new_key_strides: [u64; 3],
    pub new_value_strides: [u64; 3],
    pub packed_new: u32,
    pub rotary_dim: u32,
    pub interleaved: u32,
}

// SAFETY: All fields are plain integers and zero is a valid representation.
unsafe impl cuda_core::DeviceCopy for CacheTransform {}

#[cuda_module]
pub(super) mod kernels {
    use super::super::metadata::{ForwardProblem, Sequence};
    use super::{CacheSequence, CacheTransform};
    use cuda_device::convert::{cvt_f16x2_f32, cvt_f32_f16x2_lo, f32_to_bf16_rne};
    use cuda_device::float::fma_rn_f32;
    use cuda_device::{kernel, launch_bounds, launch_contract, thread};

    #[inline(always)]
    fn widen(value: u16, bf16: bool) -> f32 {
        if bf16 {
            f32::from_bits(u32::from(value) << 16)
        } else {
            cvt_f32_f16x2_lo(u32::from(value))
        }
    }

    #[inline(always)]
    unsafe fn load_rotated(
        src: *const u16,
        channel: u32,
        position: u32,
        transform: &CacheTransform,
        cos: *const u16,
        sin: *const u16,
        bf16: bool,
    ) -> u16 {
        let value = unsafe { *src.add(channel as usize) };
        if channel >= transform.rotary_dim {
            return value;
        }
        let half = transform.rotary_dim / 2;
        let (pair, coefficient, second) = if transform.interleaved != 0 {
            (channel ^ 1, channel / 2, channel % 2 != 0)
        } else if channel < half {
            (channel + half, channel, false)
        } else {
            (channel - half, channel - half, true)
        };
        let offset = position as usize * half as usize + coefficient as usize;
        let cosine = widen(unsafe { *cos.add(offset) }, bf16);
        let sine = widen(unsafe { *sin.add(offset) }, bf16);
        let paired_value = widen(unsafe { *src.add(pair as usize) }, bf16);
        let signed_pair = if second { paired_value } else { -paired_value };
        let rotated = fma_rn_f32(widen(value, bf16), cosine, signed_pair * sine);
        if bf16 {
            f32_to_bf16_rne(rotated)
        } else {
            cvt_f16x2_f32(rotated, 0.0) as u16
        }
    }

    /// Append cache rows and apply RoPE to new keys and a scratch copy of Q.
    ///
    /// # Safety
    /// The grid covers the maximum of effective Q and appended K lengths,
    /// with one block per row and query batch entry. Sequence and transform
    /// descriptors must authorize each address, including RoPE coefficients
    /// and page table entries. Read operands cannot overlap writes and cache
    /// destinations must be disjoint across batch entries, rows, and heads.
    /// With no rotation the Q, scratch, cos and sin pointers may be null.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1))]
    pub unsafe fn transform_cache(
        query: *const u16,
        key_new: *const u16,
        value_new: *const u16,
        key_cache: *mut u16,
        value_cache: *mut u16,
        rotated_query: *mut u16,
        cos: *const u16,
        sin: *const u16,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        cache_sequences: *const CacheSequence,
        transform: *const CacheTransform,
    ) {
        let batch = thread::blockIdx_y();
        let row = thread::blockIdx_x();
        let lane = thread::threadIdx_x();
        // SAFETY: The caller validated the batch and all sequence coordinates.
        let p = unsafe { &*problem };
        let sequence = unsafe { &*sequences.add(batch as usize) };
        let append = unsafe { &*cache_sequences.add(batch as usize) };
        let params = unsafe { &*transform };

        if row < append.new_len {
            let source_batch = if params.packed_new == 0 { batch } else { 0 };
            let source_row = append.new_start + row;
            let destination = append.old_key_len + row;
            let (cache_batch, cache_row) = unsafe { p.kv_coords(sequence, destination) };
            let position = append.rotary_start + row;
            let mut element = lane;
            while element < p.num_kv_heads * p.head_dim {
                let head = element / p.head_dim;
                let channel = element % p.head_dim;
                let source_k = ForwardProblem::kv_offset(
                    params.new_key_strides,
                    source_batch,
                    source_row,
                    head,
                );
                let source_v = ForwardProblem::kv_offset(
                    params.new_value_strides,
                    source_batch,
                    source_row,
                    head,
                );
                let destination_k =
                    ForwardProblem::kv_offset(p.k_strides, cache_batch, cache_row, head);
                let destination_v =
                    ForwardProblem::kv_offset(p.v_strides, cache_batch, cache_row, head);
                unsafe {
                    *key_cache.add(destination_k + channel as usize) = load_rotated(
                        key_new.add(source_k),
                        channel,
                        position,
                        params,
                        cos,
                        sin,
                        p.dtype != 0,
                    );
                    *value_cache.add(destination_v + channel as usize) =
                        *value_new.add(source_v + channel as usize);
                }
                element += 128;
            }
        }

        if params.rotary_dim != 0 && sequence.k_len != 0 && row < sequence.q_len {
            let source_batch = if p.packed_q == 0 { batch } else { 0 };
            let advance =
                p.causal != 0 || p.window_left >= 0 || p.window_right >= 0 || p.attention_chunk > 0;
            let position = append.rotary_start + if advance { row } else { 0 };
            let mut element = lane;
            while element < p.num_heads * p.head_dim {
                let head = element / p.head_dim;
                let channel = element % p.head_dim;
                let source = ForwardProblem::kv_offset(
                    params.query_strides,
                    source_batch,
                    sequence.q_start + row,
                    head,
                );
                let destination = p.q_offset(sequence, batch, row, head);
                unsafe {
                    *rotated_query.add(destination + channel as usize) = load_rotated(
                        query.add(source),
                        channel,
                        position,
                        params,
                        cos,
                        sin,
                        p.dtype != 0,
                    );
                }
                element += 128;
            }
        }
    }
}
