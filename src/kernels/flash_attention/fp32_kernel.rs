use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use cuda_device::float::{ex2_approx_f32, fma_rn_f32};
    use cuda_device::{SharedArray, kernel, launch_bounds, launch_contract, thread, warp};

    const WARP_SIZE: usize = 32;
    const BLOCK_THREADS: usize = 128;
    const QUERIES_PER_BLOCK: usize = BLOCK_THREADS / WARP_SIZE;
    const KEYS_PER_TILE: usize = 8;
    const MAX_HEAD_DIM: usize = 256;
    const CHANNELS_PER_LANE: usize = MAX_HEAD_DIM / WARP_SIZE;
    const TILE_ELEMENTS: usize = KEYS_PER_TILE * MAX_HEAD_DIM;

    #[inline(always)]
    fn exp(value: f32) -> f32 {
        ex2_approx_f32(value * core::f32::consts::LOG2_E)
    }

    /// Fused dense attention with shared K/V tiles and a single query per warp.
    ///
    /// # Safety
    ///
    /// Launch with grid `(ceil(query_len / 4), num_heads, batch)` and block
    /// `(128, 1, 1)`. Q and output must cover contiguous BSHD buffers of shape
    /// `[batch, query_len, num_heads, head_dim]`. K and V must cover buffers
    /// of shape `[batch, key_len, kv_heads, head_dim]`. The output must be
    /// writable and disjoint from the inputs. Both head counts must be
    /// positive, `num_heads` must be divisible by `kv_heads`, and `head_dim`
    /// must be in `1..=256`. Buffers must remain valid throughout execution.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1))]
    pub unsafe fn flash_attention_f32(
        query: *const f32,
        key: *const f32,
        value: *const f32,
        output: *mut f32,
        query_len: u32,
        key_len: u32,
        num_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        scale: f32,
        causal: u32,
    ) {
        static mut KEYS: SharedArray<f32, TILE_ELEMENTS> = SharedArray::UNINIT;
        static mut VALUES: SharedArray<f32, TILE_ELEMENTS> = SharedArray::UNINIT;

        let thread = thread::threadIdx_x() as usize;
        let lane = thread % WARP_SIZE;
        let warp = thread / WARP_SIZE;
        let first_query = thread::blockIdx_x() as usize * QUERIES_PER_BLOCK;
        let query_row = first_query + warp;
        let head = thread::blockIdx_y() as usize;
        let batch = thread::blockIdx_z() as usize;
        let query_len = query_len as usize;
        let key_len = key_len as usize;
        let num_heads = num_heads as usize;
        let kv_heads = kv_heads as usize;
        let dim = head_dim as usize;
        let kv_head = head / (num_heads / kv_heads);
        let active_query = query_row < query_len;
        let query_offset = ((batch * query_len + query_row) * num_heads + head) * dim;
        let kv_head_offset = (batch * key_len * kv_heads + kv_head) * dim;
        let kv_row_stride = kv_heads * dim;

        // The reference aligns the causal diagonal to the end of both sequences.
        let (query_keys, block_keys) = if causal != 0 {
            let rows_remaining = query_len - query_row.min(query_len - 1) - 1;
            let last_query = (first_query + QUERIES_PER_BLOCK - 1).min(query_len - 1);
            let block_rows_remaining = query_len - last_query - 1;
            (
                key_len.saturating_sub(rows_remaining),
                key_len.saturating_sub(block_rows_remaining),
            )
        } else {
            (key_len, key_len)
        };

        let mut q = [0.0_f32; CHANNELS_PER_LANE];
        let mut out = [0.0_f32; CHANNELS_PER_LANE];
        if active_query && query_keys != 0 {
            #[unroll]
            for channel in 0..CHANNELS_PER_LANE {
                let column = lane + channel * WARP_SIZE;
                if column < dim {
                    // SAFETY: The active row and this column are in the Q buffer.
                    q[channel] = unsafe { *query.add(query_offset + column) };
                }
            }
        }
        let mut row_max = f32::NEG_INFINITY;
        let mut row_sum = 0.0_f32;

        // SAFETY: The shared arrays belong to this block and are accessed only
        // in the load and compute phases separated by block barriers below.
        let keys = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
        let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
        let mut tile_start = 0;
        while tile_start < block_keys {
            let tile_rows = (block_keys - tile_start).min(KEYS_PER_TILE);
            let mut element = thread;
            while element < tile_rows * dim {
                let row = element / dim;
                let column = element % dim;
                let offset = kv_head_offset + (tile_start + row) * kv_row_stride + column;
                // SAFETY: Threads write disjoint shared elements, and the
                // tile covers only valid K/V rows and columns.
                unsafe {
                    *keys.add(element) = *key.add(offset);
                    *values.add(element) = *value.add(offset);
                }
                element += BLOCK_THREADS;
            }
            thread::sync_threads();

            // This predicate is warp-uniform. Even inactive warps participate
            // in both block barriers so that partial CTA tiles are safe.
            if active_query && tile_start < query_keys {
                let valid_rows = (query_keys - tile_start).min(tile_rows);
                let mut scores = [f32::NEG_INFINITY; KEYS_PER_TILE];
                let mut new_max = row_max;
                #[unroll]
                for row in 0..KEYS_PER_TILE {
                    if row < valid_rows {
                        let mut dot = 0.0_f32;
                        #[unroll]
                        for channel in 0..CHANNELS_PER_LANE {
                            let column = lane + channel * WARP_SIZE;
                            if column < dim {
                                // SAFETY: The previous barrier publishes this
                                // in-bounds key element to every query warp.
                                let k = unsafe { *keys.add(row * dim + column) };
                                dot = fma_rn_f32(q[channel], k, dot);
                            }
                        }
                        let score = warp::reduce_sum_f32(dot) * scale;
                        scores[row] = score;
                        new_max = new_max.max(score);
                    }
                }

                // Transition the previous tile's denominator and numerator
                // into the new maximum's frame before adding this tile's terms.
                let baseline = if new_max == f32::NEG_INFINITY {
                    0.0
                } else {
                    new_max
                };
                let rescale = exp(row_max - baseline);
                row_sum *= rescale;
                #[unroll]
                for channel in 0..CHANNELS_PER_LANE {
                    out[channel] *= rescale;
                }

                #[unroll]
                for row in 0..KEYS_PER_TILE {
                    if row < valid_rows {
                        let weight = exp(scores[row] - baseline);
                        row_sum += weight;
                        #[unroll]
                        for channel in 0..CHANNELS_PER_LANE {
                            let column = lane + channel * WARP_SIZE;
                            if column < dim {
                                // SAFETY: This value belongs to the same
                                // initialized tile and valid row as its score.
                                let v = unsafe { *values.add(row * dim + column) };
                                out[channel] = fma_rn_f32(weight, v, out[channel]);
                            }
                        }
                    }
                }
                row_max = new_max;
            }
            thread::sync_threads();
            tile_start += tile_rows;
        }

        if active_query {
            let inv_sum = if row_sum == 0.0 { 0.0 } else { 1.0 / row_sum };
            #[unroll]
            for channel in 0..CHANNELS_PER_LANE {
                let column = lane + channel * WARP_SIZE;
                if column < dim {
                    // SAFETY: The active row and this column are in the output.
                    // Block, warp, lane, and channel uniquely select a cell.
                    unsafe { *output.add(query_offset + column) = out[channel] * inv_sum };
                }
            }
        }
    }
}
