//! Shared FlashAttention layouts and per-sequence coordinates.

use cuda_host::cuda_module;

/// Host and device ABI. Q, K, V and O strides are in elements, ordered B/S/H.
/// Packed tensors omit B. For paged K and V, the B stride advances one page.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ForwardProblem {
    pub q_strides: [u64; 3],
    pub k_strides: [u64; 3],
    pub v_strides: [u64; 3],
    pub o_strides: [u64; 3],
    pub page_table: *const i32,
    pub page_table_batch_stride: u64,
    pub batch_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub max_seqlen_q: u32,
    pub max_seqlen_k: u32,
    /// Whether the physical K/V storage is empty in the reference API.
    pub global_empty_kv: u32,
    pub total_q: u32,
    /// Zero for FP16, one for BF16.
    pub dtype: u32,
    pub causal: u32,
    pub packed_q: u32,
    /// Zero for contiguous or packed K/V.
    pub page_size: u32,
    pub pack_gqa: u32,
    pub scale: f32,
    pub softcap: f32,
    /// Negative denotes an unbounded side of the window.
    pub window_left: i32,
    pub window_right: i32,
    pub attention_chunk: i32,
}

// SAFETY: This C-layout descriptor contains only scalars and a nullable
// GPU address. Copying it does not dereference the address or transfer ownership.
unsafe impl cuda_core::DeviceCopy for ForwardProblem {}
// SAFETY: The pointer is an immutable device address. Host-side sharing does
// not grant access to its storage, which is owned and leased by the plan.
unsafe impl Send for ForwardProblem {}
unsafe impl Sync for ForwardProblem {}

/// Coordinates resolved for one query batch entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub q_start: u32,
    /// Packed token offset plus left padding, or just left padding.
    pub k_start: u32,
    pub q_len: u32,
    /// The logical key length excludes left padding.
    pub k_len: u32,
    /// Physical Q length, including rows excluded by seqused_q.
    pub q_extent: u32,
    /// Zero for packed K/V. For paged K/V this is the page table row.
    pub kv_batch: u32,
}

// SAFETY: This C-layout descriptor consists entirely of plain integers.
unsafe impl cuda_core::DeviceCopy for Sequence {}

impl ForwardProblem {
    /// Normalize the public window parameters using the static sequence extents.
    pub fn configure_mask(
        &mut self,
        mut causal: bool,
        window_left: i32,
        window_right: i32,
        attention_chunk: i32,
    ) {
        let mut left = if i64::from(window_left) >= i64::from(self.max_seqlen_k) - 1 {
            -1
        } else {
            window_left
        };
        let mut right = if i64::from(window_right) >= i64::from(self.max_seqlen_q) - 1 {
            -1
        } else {
            window_right
        };
        let paged_short_query = self.page_size != 0 && (65..=128).contains(&self.head_dim);
        if self.max_seqlen_q == 1
            && left == -1
            && right == -1
            && attention_chunk == 0
            && !paged_short_query
        {
            causal = false;
        }
        if causal {
            right = 0;
        }
        // A zero right window selects the causal specialization when there
        // is no left window or chunk.
        self.causal = u32::from(left < 0 && right == 0 && attention_chunk == 0);
        if attention_chunk > 0 {
            let limit = attention_chunk - 1;
            left = if left < 0 { limit } else { left.min(limit) };
            right = if right < 0 { limit } else { right.min(limit) };
        }
        self.window_left = left;
        self.window_right = right;
        self.attention_chunk = attention_chunk;
    }

    #[inline(always)]
    pub fn q_offset(&self, sequence: &Sequence, batch: u32, q: u32, head: u32) -> usize {
        self.qo_offset(self.q_strides, sequence, batch, q, head)
    }

    #[inline(always)]
    pub fn o_offset(&self, sequence: &Sequence, batch: u32, q: u32, head: u32) -> usize {
        self.qo_offset(self.o_strides, sequence, batch, q, head)
    }

    #[inline(always)]
    fn qo_offset(
        &self,
        strides: [u64; 3],
        sequence: &Sequence,
        batch: u32,
        q: u32,
        head: u32,
    ) -> usize {
        let physical_batch = if self.packed_q == 0 { batch } else { 0 };
        Self::kv_offset(strides, physical_batch, sequence.q_start + q, head)
    }

    /// Resolve a logical key row to physical K/V batch and token coordinates.
    ///
    /// # Safety
    /// For paged K/V, the page table must be valid device memory covering
    /// the batch and key row. The entry must identify a valid page.
    #[inline(always)]
    pub unsafe fn kv_coords(&self, sequence: &Sequence, k: u32) -> (u32, u32) {
        let position = sequence.k_start + k;
        if self.page_size == 0 {
            return (sequence.kv_batch, position);
        }
        let entry = u64::from(sequence.kv_batch) * self.page_table_batch_stride
            + u64::from(position / self.page_size);
        // SAFETY: The caller guarantees this entry is readable and valid.
        let page = unsafe { *self.page_table.add(entry as usize) } as u32;
        (page, position % self.page_size)
    }

    /// # Safety
    /// For paged K/V, the caller must uphold the page table contract of kv_coords.
    #[inline(always)]
    pub unsafe fn k_offset(&self, sequence: &Sequence, k: u32, head: u32) -> usize {
        let (batch, token) = unsafe { self.kv_coords(sequence, k) };
        Self::kv_offset(self.k_strides, batch, token, head)
    }

    /// # Safety
    /// For paged K/V, the caller must uphold the page table contract of kv_coords.
    #[inline(always)]
    pub unsafe fn v_offset(&self, sequence: &Sequence, k: u32, head: u32) -> usize {
        let (batch, token) = unsafe { self.kv_coords(sequence, k) };
        Self::kv_offset(self.v_strides, batch, token, head)
    }

    #[inline(always)]
    pub fn kv_offset(
        [batch_stride, token_stride, head_stride]: [u64; 3],
        batch: u32,
        token: u32,
        head: u32,
    ) -> usize {
        (u64::from(batch) * batch_stride
            + u64::from(token) * token_stride
            + u64::from(head) * head_stride) as usize
    }

    /// Dense LSE is BHS. For packed Q it is [H, total_q].
    #[inline(always)]
    pub fn lse_offset(&self, sequence: &Sequence, batch: u32, q: u32, head: u32) -> usize {
        if self.packed_q == 0 {
            (batch as usize * self.num_heads as usize + head as usize) * self.max_seqlen_q as usize
                + q as usize
        } else {
            head as usize * self.total_q as usize + sequence.q_start as usize + q as usize
        }
    }

    /// Inclusive lower and exclusive upper logical key indices for a query.
    /// Both indices are clipped to the length after removing left padding.
    #[inline(always)]
    pub fn row_bounds(&self, sequence: &Sequence, query: u32) -> (u32, u32) {
        if query >= sequence.q_len {
            return (0, 0);
        }
        let key_len = i64::from(sequence.k_len);
        let center = i64::from(query) + key_len - i64::from(sequence.q_len);
        let mut start = 0;
        let mut end = key_len;
        if self.window_left >= 0 {
            start = start.max(center - i64::from(self.window_left));
        }
        if self.causal != 0 {
            end = end.min(center + 1);
        } else if self.window_right >= 0 {
            end = end.min(center + i64::from(self.window_right) + 1);
        }
        if self.attention_chunk > 0 {
            let chunk = i64::from(self.attention_chunk);
            let chunk_start = center - center.rem_euclid(chunk);
            start = start.max(chunk_start);
            end = end.min(chunk_start + chunk);
        }
        let start = start.min(key_len);
        (start as u32, end.max(start) as u32)
    }

    #[inline(always)]
    pub fn allows(&self, sequence: &Sequence, query: u32, key: u32) -> bool {
        let (start, end) = self.row_bounds(sequence, query);
        key >= start && key < end
    }
}

/// Raw, device-resident sequence arrays. Null denotes a missing option.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SequenceInput {
    pub cu_seqlens_q: *const i32,
    pub cu_seqlens_k: *const i32,
    pub seqused_q: *const i32,
    pub seqused_k: *const i32,
    pub leftpad_k: *const i32,
    pub kv_batch_idx: *const i32,
    pub dense_seqlen_q: u32,
    pub dense_seqlen_k: u32,
}

// SAFETY: The fields are nullable device addresses and unsigned integers.
unsafe impl cuda_core::DeviceCopy for SequenceInput {}

#[cuda_module]
pub mod kernels {
    use super::{ForwardProblem, Sequence, SequenceInput};
    use cuda_device::{kernel, launch_bounds, launch_contract, thread};

    /// Resolve one descriptor per query batch element, keeping metadata on the GPU.
    ///
    /// # Safety
    /// The grid must cover the batch size. Both input descriptors must be valid
    /// GPU memory, and each non-null array must hold a non-negative entry per
    /// batch (plus a terminal entry for each cumulative length array).
    /// Cumulative offsets are monotonic and bounded by the packed tensors.
    /// Effective lengths fit their physical sequence extents. Left padding
    /// fits the effective key length. Remapped batch indices are in bounds,
    /// and remapping is mutually exclusive with packed K/V. The writable
    /// output array must cover the full batch and be disjoint from all inputs.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 1, block = (128, 1, 1))]
    pub unsafe fn resolve_sequences(
        output: *mut Sequence,
        problem: *const ForwardProblem,
        input: *const SequenceInput,
    ) {
        let batch = thread::blockIdx_x() as usize * 128 + thread::threadIdx_x() as usize;
        if batch >= unsafe { (*problem).batch_size } as usize {
            return;
        }
        // SAFETY: The launch contract and caller ensure valid non-overlapping
        // inputs and a unique output element per thread.
        unsafe {
            let input = &*input;
            let (q_start, q_extent) = start_extent(input.cu_seqlens_q, batch, input.dense_seqlen_q);
            let (k_base, k_extent) = start_extent(input.cu_seqlens_k, batch, input.dense_seqlen_k);
            let q_len = read_or(input.seqused_q, batch, q_extent);
            let k_used = read_or(input.seqused_k, batch, k_extent);
            let leftpad = read_or(input.leftpad_k, batch, 0);
            let kv_batch = if input.cu_seqlens_k.is_null() {
                read_or(input.kv_batch_idx, batch, batch as u32)
            } else {
                0
            };
            *output.add(batch) = Sequence {
                q_start,
                k_start: k_base + leftpad,
                q_len,
                k_len: k_used - leftpad,
                q_extent,
                kv_batch,
            };
        }
    }

    #[inline(always)]
    unsafe fn start_extent(cu: *const i32, batch: usize, dense_len: u32) -> (u32, u32) {
        if cu.is_null() {
            return (0, dense_len);
        }
        // SAFETY: The caller guarantees adjacent offsets are readable and monotonic.
        unsafe {
            let start = *cu.add(batch) as u32;
            let end = *cu.add(batch + 1) as u32;
            (start, end - start)
        }
    }

    #[inline(always)]
    unsafe fn read_or(array: *const i32, batch: usize, default: u32) -> u32 {
        if array.is_null() {
            default
        } else {
            // SAFETY: For a present array the caller guarantees a valid entry.
            unsafe { *array.add(batch) as u32 }
        }
    }
}
