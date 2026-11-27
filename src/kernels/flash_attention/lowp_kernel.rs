//! Ada forward attention with warp-distributed SM80 MMA fragments.

use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use super::super::metadata::{ForwardProblem, Sequence};
    use super::super::schedule::{
        DECODE_BALANCED_SPLITS, DECODE_KEY_STAGE, ForwardSchedule, KEY_MICROTILE,
        LOGICAL_QUERY_TILE, STAGE_QUERY, VECTOR_OUTPUT, WorkTile,
    };
    use cuda_device::async_copy::{cp_async_ca_16, cp_async_commit_group, cp_async_wait_all};
    use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
    use cuda_device::convert::{cvt_bf16x2_f32, cvt_f16x2_f32};
    use cuda_device::float::{ex2_approx_f32, lg2_approx_f32, tanh_approx_f32};
    use cuda_device::vector::{F32x2, U32x4};
    use cuda_device::wmma::{
        ldmatrix_x2, ldmatrix_x2_trans, mma_m16n8k16_f32_bf16, mma_m16n8k16_f32_f16,
    };
    use cuda_device::{
        DynamicSharedArray, SharedArray, kernel, launch_bounds, launch_contract, thread, warp,
    };

    const KEY_TILE: u32 = KEY_MICROTILE;
    const WARP: u32 = 32;
    const DECODE_COPY_THREADS: u32 = 64;
    const MMA_M: u32 = 16;
    const MMA_N: usize = 8;
    const MMA_K: usize = 16;
    const COPY_ELEMENTS: usize = 8;

    #[inline(always)]
    fn exp(x: f32) -> f32 {
        ex2_approx_f32(x * core::f32::consts::LOG2_E)
    }

    #[inline(always)]
    fn narrow(lo: f32, hi: f32, bf16: bool) -> u32 {
        if bf16 {
            cvt_bf16x2_f32(lo, hi)
        } else {
            cvt_f16x2_f32(lo, hi)
        }
    }

    #[inline(always)]
    fn mma(c: [f32; 4], a: [u32; 4], b: [u32; 2], bf16: bool) -> [f32; 4] {
        // Every lane of the warp calls this with the same dtype.
        unsafe {
            if bf16 {
                mma_m16n8k16_f32_bf16(c, a, b)
            } else {
                mma_m16n8k16_f32_f16(c, a, b)
            }
        }
    }

    #[inline(always)]
    fn pack(lo: u16, hi: u16) -> u32 {
        (lo as u32) | ((hi as u32) << 16)
    }

    #[inline(always)]
    unsafe fn load_pair(src: *const u16) -> u32 {
        unsafe {
            if src as usize & 3 == 0 {
                *src.cast::<u32>()
            } else {
                pack(*src, *src.add(1))
            }
        }
    }

    #[inline(always)]
    unsafe fn store_pair(dst: *mut u16, pair: u32) {
        unsafe {
            if dst as usize & 3 == 0 {
                *dst.cast::<u32>() = pair;
            } else {
                *dst = pair as u16;
                *dst.add(1) = (pair >> 16) as u16;
            }
        }
    }

    /// XOR the 16-byte vectors within each 32-element segment. This lets
    /// adjacent V rows feed different banks while preserving vector alignment.
    #[inline(always)]
    fn shared_index<const WIDTH: usize>(row: usize, col: usize) -> usize {
        row * WIDTH + (col ^ ((row & 3) * COPY_ELEMENTS))
    }

    #[inline(always)]
    unsafe fn copy_vector(dst: *mut u16, src: *const u16) {
        unsafe {
            if src as usize & 15 == 0 {
                cp_async_ca_16(dst.cast(), src.cast());
            } else {
                for i in 0..COPY_ELEMENTS {
                    thread::__unroll_config::<0>();
                    *dst.add(i) = *src.add(i);
                }
            }
        }
    }

    /// A stage has one swizzled row-major tile each of K and V. Every thread
    /// has disjoint vector destinations, and the caller publishes the stage
    /// with both an async wait and a CTA barrier before any consumer reads it.
    #[inline(always)]
    unsafe fn load_kv<const WIDTH: usize>(
        sk: *mut u16,
        key: *const u16,
        value: *const u16,
        p: &ForwardProblem,
        seq: &Sequence,
        kv_head: u32,
        first: u32,
        last: u32,
        tid: usize,
        threads: usize,
    ) {
        let mut vector = tid;
        let sv = unsafe { sk.add(KEY_TILE as usize * WIDTH) };
        while vector < KEY_TILE as usize * (WIDTH / COPY_ELEMENTS) {
            let row = vector / (WIDTH / COPY_ELEMENTS);
            let col = (vector % (WIDTH / COPY_ELEMENTS)) * COPY_ELEMENTS;
            let idx = shared_index::<WIDTH>(row, col);
            let k_row = first + row as u32;
            unsafe {
                let dk = sk.add(idx);
                let dv = sv.add(idx);
                if k_row < last && col < p.head_dim as usize {
                    let (batch, token) = p.kv_coords(seq, k_row);
                    let k_offset = ForwardProblem::kv_offset(p.k_strides, batch, token, kv_head);
                    let v_offset = ForwardProblem::kv_offset(p.v_strides, batch, token, kv_head);
                    copy_vector(dk, key.add(k_offset + col));
                    copy_vector(dv, value.add(v_offset + col));
                } else {
                    for i in 0..COPY_ELEMENTS {
                        thread::__unroll_config::<0>();
                        *dk.add(i) = 0;
                        *dv.add(i) = 0;
                    }
                }
            }
            vector += threads;
        }
        unsafe { cp_async_commit_group() };
    }

    /// Two K16 microtiles share one copy wait and CTA barrier. Resolve the
    /// first valid row once when the stage's active rows share a page.
    #[inline(always)]
    unsafe fn load_decode_kv(
        sk: *mut u16,
        key: *const u16,
        value: *const u16,
        p: &ForwardProblem,
        seq: &Sequence,
        kv_head: u32,
        first: u32,
        last: u32,
        tid: usize,
    ) {
        const WIDTH: usize = 128;
        const ROWS: usize = DECODE_KEY_STAGE as usize;
        let active = (last - first).min(ROWS as u32);
        let linear = p.page_size == 0
            || (seq.k_start + first) % p.page_size <= p.page_size.saturating_sub(active)
                && active <= p.page_size;
        let (k_base, v_base) = if linear {
            let (batch, token) = unsafe { p.kv_coords(seq, first) };
            (
                ForwardProblem::kv_offset(p.k_strides, batch, token, kv_head),
                ForwardProblem::kv_offset(p.v_strides, batch, token, kv_head),
            )
        } else {
            (0, 0)
        };
        let sv = unsafe { sk.add(ROWS * WIDTH) };
        let vectors_per_row = WIDTH / COPY_ELEMENTS;
        let row_stride = DECODE_COPY_THREADS as usize / vectors_per_row;
        let mut row = tid / vectors_per_row;
        let col = tid % vectors_per_row * COPY_ELEMENTS;
        let aligned = linear
            && (key as usize
                | value as usize
                | (k_base << 1)
                | (v_base << 1)
                | (((p.k_strides[1] | p.v_strides[1]) as usize) << 1))
                & 15
                == 0;
        while row < ROWS {
            let idx = shared_index::<WIDTH>(row, col);
            unsafe {
                let dk = sk.add(idx);
                let dv = sv.add(idx);
                if row < active as usize {
                    let (k_offset, v_offset) = if linear {
                        (
                            k_base + row * p.k_strides[1] as usize,
                            v_base + row * p.v_strides[1] as usize,
                        )
                    } else {
                        let (batch, token) = p.kv_coords(seq, first + row as u32);
                        (
                            ForwardProblem::kv_offset(p.k_strides, batch, token, kv_head),
                            ForwardProblem::kv_offset(p.v_strides, batch, token, kv_head),
                        )
                    };
                    let k_src = key.add(k_offset + col);
                    let v_src = value.add(v_offset + col);
                    if aligned {
                        cp_async_ca_16(dk.cast(), k_src.cast());
                        cp_async_ca_16(dv.cast(), v_src.cast());
                    } else {
                        copy_vector(dk, k_src);
                        copy_vector(dv, v_src);
                    }
                } else {
                    *dk.cast::<U32x4>() = U32x4::splat(0);
                    *dv.cast::<U32x4>() = U32x4::splat(0);
                }
            }
            row += row_stride;
            // Keep the per-group copy count at the K16 kernel's level.
            if row == tid / vectors_per_row + KEY_TILE as usize {
                unsafe { cp_async_commit_group() };
            }
        }
        unsafe { cp_async_commit_group() };
    }

    #[inline(always)]
    unsafe fn load_kv_stage<const WIDTH: usize, const WIDE_KV: bool>(
        sk: *mut u16,
        key: *const u16,
        value: *const u16,
        p: &ForwardProblem,
        seq: &Sequence,
        kv_head: u32,
        first: u32,
        last: u32,
        tid: usize,
        threads: usize,
    ) {
        unsafe {
            if WIDE_KV {
                load_decode_kv(sk, key, value, p, seq, kv_head, first, last, tid);
            } else {
                load_kv::<WIDTH>(sk, key, value, p, seq, kv_head, first, last, tid, threads);
            }
        }
    }

    #[inline(always)]
    unsafe fn key_fragment<const WIDTH: usize>(sk: *const u16, row: usize, col: usize) -> [u32; 2] {
        // The selected columns are even, and both pairs lie within one
        // shared K row. Swizzling never changes the low three column bits.
        unsafe {
            [
                *sk.add(shared_index::<WIDTH>(row, col)).cast(),
                *sk.add(shared_index::<WIDTH>(row, col + 8)).cast(),
            ]
        }
    }

    #[inline(always)]
    unsafe fn value_fragment<const WIDTH: usize>(
        sv: *const u16,
        row: usize,
        col: usize,
    ) -> [u32; 2] {
        // PV's B fragment reads pairs along sequence, rather than head dim.
        unsafe {
            [
                pack(
                    *sv.add(shared_index::<WIDTH>(row, col)),
                    *sv.add(shared_index::<WIDTH>(row + 1, col)),
                ),
                pack(
                    *sv.add(shared_index::<WIDTH>(row + 8, col)),
                    *sv.add(shared_index::<WIDTH>(row + 9, col)),
                ),
            ]
        }
    }

    #[inline(always)]
    fn score(dot: f32, p: &ForwardProblem, k_row: u32, bounds: (u32, u32)) -> f32 {
        if k_row < bounds.0 || k_row >= bounds.1 {
            return f32::NEG_INFINITY;
        }
        let scaled = dot * p.scale;
        if p.softcap > 0.0 {
            p.softcap * tanh_approx_f32(scaled / p.softcap)
        } else {
            scaled
        }
    }

    /// Online softmax over one row of a score tile. Four contiguous lanes
    /// jointly own a row and each lane carries two columns of each N8 MMA.
    /// The two returned probability pairs already match PV's A fragments.
    #[inline(always)]
    fn row_probabilities(
        s: [f32; 4],
        previous: f32,
        denominator: f32,
        bf16: bool,
    ) -> (u32, u32, f32, f32, f32) {
        let mut highest = s[0].max(s[1]).max(s[2].max(s[3]));
        highest = highest.max(warp::shuffle_xor_f32_sync(u32::MAX, highest, 1));
        highest = highest.max(warp::shuffle_xor_f32_sync(u32::MAX, highest, 2));
        highest = highest.max(previous);
        let baseline = if highest == f32::NEG_INFINITY {
            0.0
        } else {
            highest
        };
        let old_weight = exp(previous - baseline);
        let a = exp(s[0] - baseline);
        let b = exp(s[1] - baseline);
        let c = exp(s[2] - baseline);
        let d = exp(s[3] - baseline);
        let mut increment = (a + b) + (c + d);
        increment += warp::shuffle_xor_f32_sync(u32::MAX, increment, 1);
        increment += warp::shuffle_xor_f32_sync(u32::MAX, increment, 2);
        (
            narrow(a, b, bf16),
            narrow(c, d, bf16),
            highest,
            denominator * old_weight + increment,
            old_weight,
        )
    }

    #[inline(always)]
    fn query_coordinate(index: u32, head_group: u32, q_per_kv: u32, packed: bool) -> (u32, u32) {
        if packed {
            (index / q_per_kv, head_group * q_per_kv + index % q_per_kv)
        } else {
            (index, head_group)
        }
    }

    struct QueryTile {
        batch: u32,
        head_group: u32,
        q_per_kv: u32,
        packed: bool,
        first: u32,
        rows: u32,
    }

    impl QueryTile {
        #[inline(always)]
        fn coordinate(&self, row: u32) -> (u32, u32) {
            query_coordinate(
                self.first + row,
                self.head_group,
                self.q_per_kv,
                self.packed,
            )
        }
    }

    #[inline(always)]
    unsafe fn stage_query_tile<const WIDTH: usize>(
        shared: *mut u16,
        query: *const u16,
        p: &ForwardProblem,
        seq: &Sequence,
        tile: &QueryTile,
        tid: usize,
        threads: usize,
    ) {
        let vectors_per_row = WIDTH / COPY_ELEMENTS;
        let mut vector = tid;
        while vector < tile.rows as usize * vectors_per_row {
            let row = vector / vectors_per_row;
            let col = vector % vectors_per_row * COPY_ELEMENTS;
            let (q, head) = tile.coordinate(row as u32);
            unsafe {
                let dst = shared.add(shared_index::<WIDTH>(row, col));
                if q < seq.q_len && col < p.head_dim as usize {
                    let src = query.add(p.q_offset(seq, tile.batch, q, head) + col);
                    copy_vector(dst, src);
                } else {
                    *dst.cast::<U32x4>() = U32x4::splat(0);
                }
            }
            vector += threads;
        }
        unsafe { cp_async_commit_group() };
    }

    #[inline(always)]
    unsafe fn staged_output<const WIDTH: usize>(
        shared: *const u16,
        output: *mut u16,
        p: &ForwardProblem,
        seq: &Sequence,
        tile: &QueryTile,
        output_extent: u32,
        tid: usize,
        threads: usize,
    ) {
        let vectors_per_row = WIDTH / COPY_ELEMENTS;
        let mut vector = tid;
        while vector < tile.rows as usize * vectors_per_row {
            let row = vector / vectors_per_row;
            let col = vector % vectors_per_row * COPY_ELEMENTS;
            let (q, head) = tile.coordinate(row as u32);
            if q < output_extent && col < p.head_dim as usize {
                unsafe {
                    let dst = output.add(p.o_offset(seq, tile.batch, q, head) + col);
                    let src = shared.add(shared_index::<WIDTH>(row, col));
                    if dst as usize & 15 == 0 {
                        *dst.cast::<U32x4>() = *src.cast::<U32x4>();
                    } else {
                        for i in 0..COPY_ELEMENTS {
                            thread::__unroll_config::<0>();
                            *dst.add(i) = *src.add(i);
                        }
                    }
                }
            }
            vector += threads;
        }
    }

    #[inline(always)]
    unsafe fn q_fragment(
        query: *const u16,
        top: usize,
        bottom: usize,
        col: usize,
        top_active: bool,
        bottom_active: bool,
        dim: usize,
    ) -> [u32; 4] {
        unsafe {
            [
                if top_active && col < dim {
                    load_pair(query.add(top + col))
                } else {
                    0
                },
                if bottom_active && col < dim {
                    load_pair(query.add(bottom + col))
                } else {
                    0
                },
                if top_active && col + 8 < dim {
                    load_pair(query.add(top + col + 8))
                } else {
                    0
                },
                if bottom_active && col + 8 < dim {
                    load_pair(query.add(bottom + col + 8))
                } else {
                    0
                },
            ]
        }
    }

    #[inline(always)]
    fn row_lse(maximum: f32, sum: f32, global_empty: bool) -> f32 {
        if global_empty {
            f32::INFINITY
        } else if sum == 0.0 {
            f32::NEG_INFINITY
        } else {
            maximum + lg2_approx_f32(sum) * core::f32::consts::LN_2
        }
    }

    #[inline(always)]
    unsafe fn store_output_fragment<const WIDTH: usize>(
        output: *mut u16,
        partial: *mut f32,
        epilogue: *mut u16,
        output_row: usize,
        tile_row: usize,
        col: usize,
        lo: f32,
        hi: f32,
        bf16: bool,
    ) {
        unsafe {
            if !partial.is_null() {
                *partial.add(output_row + col).cast::<F32x2>() = F32x2::new([lo, hi]);
            } else {
                let dst = if epilogue.is_null() {
                    output.add(output_row + col)
                } else {
                    epilogue.add(shared_index::<WIDTH>(tile_row, col))
                };
                store_pair(dst, narrow(lo, hi, bf16));
            }
        }
    }

    #[inline(always)]
    unsafe fn forward_tile<const WIDTH: usize, const GROUPS: usize, const WIDE_KV: bool>(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        output: *mut u16,
        lse: *mut f32,
        p: &ForwardProblem,
        seq: &Sequence,
        work: WorkTile,
        schedule: *const ForwardSchedule,
        smem: *mut u16,
    ) {
        let WorkTile {
            batch,
            head_group,
            q_tile,
            split,
            splits,
        } = work;
        let tid = thread::threadIdx_x();
        let threads = if WIDE_KV { WARP } else { thread::blockDim_x() };
        let copy_threads = if WIDE_KV {
            DECODE_COPY_THREADS
        } else {
            threads
        };
        let compute = !WIDE_KV || tid < WARP;
        let lane = tid % WARP;
        let q_per_kv = p.num_heads / p.num_kv_heads;
        let packed = p.pack_gqa != 0;
        let kv_head = if packed {
            head_group
        } else {
            head_group / q_per_kv
        };
        let tile_rows = (threads / WARP) * MMA_M;
        let tile_base = q_tile * tile_rows;
        let tile = QueryTile {
            batch,
            head_group,
            q_per_kv,
            packed,
            first: tile_base,
            rows: tile_rows,
        };
        let warp_base = (tid / WARP) * MMA_M;
        let row = (lane / 4) as usize;
        let pair = (lane % 4) as usize * 2;
        let top_shared_row = warp_base as usize + row;
        let bottom_shared_row = top_shared_row + 8;
        let (top_row, top_head) = tile.coordinate(top_shared_row as u32);
        let (bottom_row, bottom_head) = tile.coordinate(bottom_shared_row as u32);
        let output_extent = if p.global_empty_kv != 0 {
            seq.q_extent
        } else {
            seq.q_len
        };
        let (tile_first_q, _) = tile.coordinate(0);
        if tile_first_q >= output_extent {
            return;
        }
        let top_active = top_row < output_extent;
        let bottom_active = bottom_row < output_extent;
        let top_bounds = p.row_bounds(seq, top_row);
        let bottom_bounds = p.row_bounds(seq, bottom_row);
        let dim = p.head_dim as usize;
        let bf16 = p.dtype != 0;

        // Row bounds are monotonic in the query coordinate. The first and
        // last active query therefore bound the entire CTA's key interval.
        let (tile_last_q, _) = tile.coordinate(tile_rows - 1);
        let (mut key_start, mut key_end) = if tile_first_q < seq.q_len {
            let start = p.row_bounds(seq, tile_first_q).0;
            let end = p.row_bounds(seq, tile_last_q.min(seq.q_len - 1)).1;
            (start / KEY_TILE * KEY_TILE, end)
        } else {
            (0, 0)
        };
        let split_output = !schedule.is_null() && unsafe { (*schedule).splits > 1 };
        if split_output {
            // CTAs that intersect one logical M128 tile share the reference
            // partition for any given split, including empty tail splits.
            let logical_base = tile_base / LOGICAL_QUERY_TILE * LOGICAL_QUERY_TILE;
            let (q_lo, _) = query_coordinate(logical_base, head_group, q_per_kv, packed);
            let (q_hi, _) = query_coordinate(
                logical_base + LOGICAL_QUERY_TILE - 1,
                head_group,
                q_per_kv,
                packed,
            );
            let logical_n = unsafe { (*schedule).key_tile };
            let block_lo = p.row_bounds(seq, q_lo).0 / logical_n;
            let block_hi = p
                .row_bounds(seq, q_hi.min(seq.q_len - 1))
                .1
                .div_ceil(logical_n);
            let blocks = block_hi.saturating_sub(block_lo);
            let balanced =
                WIDE_KV && unsafe { (*schedule).geometry_flags } & DECODE_BALANCED_SPLITS != 0;
            let (split_lo, split_hi) = if balanced {
                let chunk = blocks / splits;
                let tail = blocks % splits;
                let lo = block_lo + split * chunk + split.min(tail);
                (lo, lo + chunk + u32::from(split < tail))
            } else {
                let chunk = blocks.div_ceil(splits);
                let lo = block_lo + split * chunk;
                (lo, (lo + chunk).min(block_hi))
            };
            if split_lo >= split_hi {
                key_end = key_start;
            } else {
                key_start = key_start.max(split_lo * logical_n);
                key_end = key_end.min(split_hi * logical_n);
            }
        }
        let (stages, flags) = if WIDE_KV || schedule.is_null() {
            (2, 0)
        } else {
            unsafe { ((*schedule).stages, (*schedule).geometry_flags) }
        };
        let use_shared_q = flags & STAGE_QUERY != 0;
        let vector_output = flags & VECTOR_OUTPUT != 0 && !split_output;
        let stage_rows = if WIDE_KV { DECODE_KEY_STAGE } else { KEY_TILE };
        let tile_elements = stage_rows as usize * WIDTH;
        let shared_q = if use_shared_q {
            unsafe { smem.add(stages as usize * 2 * tile_elements) }
        } else {
            core::ptr::null_mut()
        };
        let mut q = [[0_u32; 4]; GROUPS];
        if key_start < key_end && compute {
            if use_shared_q {
                unsafe {
                    stage_query_tile::<WIDTH>(
                        shared_q,
                        query,
                        p,
                        seq,
                        &tile,
                        tid as usize,
                        threads as usize,
                    )
                };
            } else {
                let top_offset = p.q_offset(seq, batch, top_row, top_head);
                let bottom_offset = p.q_offset(seq, batch, bottom_row, bottom_head);
                for group in 0..GROUPS {
                    thread::__unroll_config::<0>();
                    q[group] = unsafe {
                        q_fragment(
                            query,
                            top_offset,
                            bottom_offset,
                            group * MMA_K + pair,
                            top_active,
                            bottom_active,
                            dim,
                        )
                    };
                }
            }
        }

        let mut stage = 0;
        let mut stage_row = 0;
        let mut first = key_start;
        let mut maxima = [f32::NEG_INFINITY; 2];
        let mut sums = [0.0_f32; 2];
        let mut output_fragments = [[[0.0_f32; 4]; 2]; GROUPS];

        if first < key_end {
            unsafe {
                load_kv_stage::<WIDTH, WIDE_KV>(
                    smem,
                    key,
                    value,
                    p,
                    seq,
                    kv_head,
                    first,
                    key_end,
                    tid as usize,
                    copy_threads as usize,
                );
                cp_async_wait_all();
            }
            thread::sync_threads();
        }

        while first < key_end {
            let alternate = stage ^ 1;
            // While the current stage feeds both MMAs, populate the alternate
            // stage. The final wait/barrier also retires reads of this stage
            // before it becomes the next iteration's prefetch destination.
            let (sk, sv) = unsafe {
                let sk = smem.add(stage * 2 * tile_elements);
                let next = first + stage_rows;
                if (!WIDE_KV || stage_row == 0) && stages == 2 && next < key_end {
                    let nk = smem.add(alternate * 2 * tile_elements);
                    load_kv_stage::<WIDTH, WIDE_KV>(
                        nk,
                        key,
                        value,
                        p,
                        seq,
                        kv_head,
                        next,
                        key_end,
                        tid as usize,
                        copy_threads as usize,
                    );
                }
                let row_offset = if WIDE_KV {
                    stage_row as usize * WIDTH
                } else {
                    0
                };
                (sk.add(row_offset), sk.add(tile_elements + row_offset))
            };

            // Warp 1 joins both async waits and every CTA barrier while
            // warp 0 alone reads the loaded stages and updates its MMA state.
            if compute {
                let mut scores_left = [0.0_f32; 4];
                let mut scores_right = [0.0_f32; 4];
                for group in 0..GROUPS {
                    thread::__unroll_config::<0>();
                    let col = group * MMA_K + pair;
                    let (kl, kr) = unsafe {
                        if WIDE_KV {
                            // The first 16 lanes supply aligned row addresses
                            // for the two 8x8 K matrices in each B fragment.
                            let matrix_row = (lane & 7) as usize;
                            let matrix_col = group * MMA_K + (lane & 8) as usize;
                            (
                                ldmatrix_x2(
                                    sk.add(shared_index::<WIDTH>(matrix_row, matrix_col)).cast(),
                                ),
                                ldmatrix_x2(
                                    sk.add(shared_index::<WIDTH>(matrix_row + 8, matrix_col))
                                        .cast(),
                                ),
                            )
                        } else {
                            (
                                key_fragment::<WIDTH>(sk, row, col),
                                key_fragment::<WIDTH>(sk, row + 8, col),
                            )
                        }
                    };
                    let q_frag = if use_shared_q {
                        unsafe {
                            [
                                *shared_q
                                    .add(shared_index::<WIDTH>(top_shared_row, col))
                                    .cast(),
                                *shared_q
                                    .add(shared_index::<WIDTH>(bottom_shared_row, col))
                                    .cast(),
                                *shared_q
                                    .add(shared_index::<WIDTH>(top_shared_row, col + 8))
                                    .cast(),
                                *shared_q
                                    .add(shared_index::<WIDTH>(bottom_shared_row, col + 8))
                                    .cast(),
                            ]
                        }
                    } else {
                        q[group]
                    };
                    scores_left = mma(scores_left, q_frag, kl, bf16);
                    scores_right = mma(scores_right, q_frag, kr, bf16);
                }

                let k = first + pair as u32;
                let (p0, p2, m0, sum0, old0) = row_probabilities(
                    [
                        score(scores_left[0], p, k, top_bounds),
                        score(scores_left[1], p, k + 1, top_bounds),
                        score(scores_right[0], p, k + 8, top_bounds),
                        score(scores_right[1], p, k + 9, top_bounds),
                    ],
                    maxima[0],
                    sums[0],
                    bf16,
                );
                let (p1, p3, m1, sum1, old1) = row_probabilities(
                    [
                        score(scores_left[2], p, k, bottom_bounds),
                        score(scores_left[3], p, k + 1, bottom_bounds),
                        score(scores_right[2], p, k + 8, bottom_bounds),
                        score(scores_right[3], p, k + 9, bottom_bounds),
                    ],
                    maxima[1],
                    sums[1],
                    bf16,
                );
                maxima = [m0, m1];
                sums = [sum0, sum1];

                let probabilities = [p0, p1, p2, p3];
                for group in 0..GROUPS {
                    thread::__unroll_config::<0>();
                    for half in 0..2 {
                        thread::__unroll_config::<0>();
                        let col = group * MMA_K + half * MMA_N + row;
                        let v = unsafe {
                            if WIDE_KV {
                                // Transpose the two V matrices to pair rows
                                // along the PV reduction dimension.
                                ldmatrix_x2_trans(
                                    sv.add(shared_index::<WIDTH>((lane & 15) as usize, col - row))
                                        .cast(),
                                )
                            } else {
                                value_fragment::<WIDTH>(sv, pair, col)
                            }
                        };
                        let old = output_fragments[group][half];
                        output_fragments[group][half] = mma(
                            [old[0] * old0, old[1] * old0, old[2] * old1, old[3] * old1],
                            probabilities,
                            v,
                            bf16,
                        );
                    }
                }
            }

            first += KEY_TILE;
            if WIDE_KV {
                stage_row += KEY_TILE;
                if stage_row < stage_rows {
                    continue;
                }
                stage_row = 0;
            }
            if first < key_end {
                if stages == 1 {
                    thread::sync_threads();
                    unsafe {
                        load_kv_stage::<WIDTH, WIDE_KV>(
                            smem,
                            key,
                            value,
                            p,
                            seq,
                            kv_head,
                            first,
                            key_end,
                            tid as usize,
                            threads as usize,
                        )
                    };
                }
                unsafe { cp_async_wait_all() };
                thread::sync_threads();
            }
            if stages == 2 {
                stage = alternate;
            }
        }

        if !compute {
            return;
        }
        let inv0 = if sums[0] == 0.0 { 0.0 } else { sums[0].recip() };
        let inv1 = if sums[1] == 0.0 { 0.0 } else { sums[1].recip() };
        let (lse, lse_base) = if split_output {
            let s = unsafe { &*schedule };
            (
                s.partial_lse as *mut f32,
                split as usize * s.lse_elements as usize,
            )
        } else {
            (lse, 0)
        };
        let top_lse = lse_base + p.lse_offset(seq, batch, top_row, top_head);
        let bottom_lse = lse_base + p.lse_offset(seq, batch, bottom_row, bottom_head);
        if pair == 0 {
            if top_active {
                unsafe { *lse.add(top_lse) = row_lse(maxima[0], sums[0], p.global_empty_kv != 0) };
            }
            if bottom_active {
                unsafe {
                    *lse.add(bottom_lse) = row_lse(maxima[1], sums[1], p.global_empty_kv != 0)
                };
            }
        }

        let (top_out, bottom_out) = if split_output {
            (top_lse * dim, bottom_lse * dim)
        } else if vector_output {
            (0, 0)
        } else {
            (
                p.o_offset(seq, batch, top_row, top_head),
                p.o_offset(seq, batch, bottom_row, bottom_head),
            )
        };
        let partial = if split_output {
            unsafe { (*schedule).partial_output as *mut f32 }
        } else {
            core::ptr::null_mut()
        };
        let epilogue = if vector_output {
            // The scratch is reused only after every warp finishes
            // consuming the current K/V stage and shared Q.
            thread::sync_threads();
            smem
        } else {
            core::ptr::null_mut()
        };
        for group in 0..GROUPS {
            thread::__unroll_config::<0>();
            for half in 0..2 {
                thread::__unroll_config::<0>();
                let col = group * MMA_K + half * MMA_N + pair;
                let acc = output_fragments[group][half];
                if col < dim {
                    unsafe {
                        if top_active {
                            store_output_fragment::<WIDTH>(
                                output,
                                partial,
                                epilogue,
                                top_out,
                                top_shared_row,
                                col,
                                acc[0] * inv0,
                                acc[1] * inv0,
                                bf16,
                            );
                        }
                        if bottom_active {
                            store_output_fragment::<WIDTH>(
                                output,
                                partial,
                                epilogue,
                                bottom_out,
                                bottom_shared_row,
                                col,
                                acc[2] * inv1,
                                acc[3] * inv1,
                                bf16,
                            );
                        }
                    }
                }
            }
        }
        if vector_output {
            thread::sync_threads();
            unsafe {
                staged_output::<WIDTH>(
                    epilogue,
                    output,
                    p,
                    seq,
                    &tile,
                    output_extent,
                    tid as usize,
                    threads as usize,
                )
            };
        }
    }

    #[inline(always)]
    unsafe fn dispatch(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        output: *mut u16,
        lse: *mut f32,
        p: &ForwardProblem,
        sequences: *const Sequence,
        work: WorkTile,
        schedule: *const ForwardSchedule,
        smem: *mut u16,
    ) {
        unsafe {
            let seq = &*sequences.add(work.batch as usize);
            match p.head_dim {
                1..=64 => forward_tile::<64, 4, false>(
                    query, key, value, output, lse, p, seq, work, schedule, smem,
                ),
                65..=96 => forward_tile::<96, 6, false>(
                    query, key, value, output, lse, p, seq, work, schedule, smem,
                ),
                97..=128 => forward_tile::<128, 8, false>(
                    query, key, value, output, lse, p, seq, work, schedule, smem,
                ),
                129..=192 => forward_tile::<192, 12, false>(
                    query, key, value, output, lse, p, seq, work, schedule, smem,
                ),
                _ => forward_tile::<256, 16, false>(
                    query, key, value, output, lse, p, seq, work, schedule, smem,
                ),
            }
        }
    }

    #[inline(always)]
    unsafe fn forward_grid<const WIDE_KV: bool>(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        output: *mut u16,
        lse: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        schedule: *const ForwardSchedule,
        work_slot: *mut WorkTile,
        smem: *mut u16,
    ) {
        let p = unsafe { &*problem };
        let persistent = !schedule.is_null() && unsafe { (*schedule).semaphore != 0 };
        loop {
            let work = if persistent {
                let s = unsafe { &*schedule };
                if thread::threadIdx_x() == 0 {
                    let next = unsafe {
                        DeviceAtomicU32::from_ptr(s.semaphore as *mut u32)
                            .fetch_add(1, AtomicOrdering::Relaxed)
                    };
                    let work = if next < s.task_count {
                        unsafe { s.work_tile(p.batch_size, next) }
                    } else {
                        WorkTile {
                            batch: u32::MAX,
                            head_group: 0,
                            q_tile: 0,
                            split: 0,
                            splits: 1,
                        }
                    };
                    unsafe { *work_slot = work };
                }
                thread::sync_threads();
                let work = unsafe { *work_slot };
                if work.batch == u32::MAX {
                    return;
                }
                work
            } else if WIDE_KV
                && !schedule.is_null()
                && unsafe { (*schedule).geometry_flags } & DECODE_BALANCED_SPLITS != 0
            {
                let s = unsafe { &*schedule };
                let ticket = thread::blockIdx_x();
                if ticket >= s.task_count {
                    return;
                }
                unsafe { s.work_tile(p.batch_size, ticket) }
            } else {
                let splits = if schedule.is_null() {
                    1
                } else {
                    unsafe { (*schedule).splits }
                };
                let tile = thread::blockIdx_x();
                WorkTile {
                    batch: thread::blockIdx_z(),
                    head_group: thread::blockIdx_y(),
                    q_tile: tile / splits,
                    split: tile % splits,
                    splits,
                }
            };
            unsafe {
                if WIDE_KV {
                    let seq = &*sequences.add(work.batch as usize);
                    forward_tile::<128, 8, true>(
                        query, key, value, output, lse, p, seq, work, schedule, smem,
                    );
                } else {
                    dispatch(
                        query, key, value, output, lse, p, sequences, work, schedule, smem,
                    );
                }
            };
            if !persistent {
                return;
            }
            thread::sync_threads();
        }
    }

    /// Launch either one work tile per CTA or a persistent SM8x grid. In
    /// single-tile mode, x traverses split indices inside each query tile.
    /// Packing uses one head group per KV head, with query_extent measured
    /// in query-row × heads-per-group.
    ///
    /// # Safety
    ///
    /// The tensors, metadata and launch configuration must satisfy the
    /// forward host API's shape, stride, ownership and lifetime contracts.
    /// Launch one of the plan's warp-aligned block shapes, with its shared
    /// byte count covering the selected Q/K/V and output stages. The
    /// largest allocation is 36 KiB for staged D192 Q with one K/V stage.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 3,
        dynamic_shared_range = (4096, 36864),
        dynamic_shared_alignment = 16,
        min_compute_capability = (8, 0),
    )]
    pub unsafe fn flash_attention_lowp(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        output: *mut u16,
        lse: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        schedule: *const ForwardSchedule,
    ) {
        static mut WORK: SharedArray<WorkTile, 1> = SharedArray::UNINIT;
        let work_slot = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WORK) };
        let smem = DynamicSharedArray::<u16>::get();
        unsafe {
            forward_grid::<false>(
                query, key, value, output, lse, problem, sequences, schedule, work_slot, smem,
            );
        }
    }

    /// Run D128 decode with one MMA warp and two warps staging K32 K/V.
    ///
    /// # Safety
    ///
    /// The forward host API's contracts apply. The plan must select the
    /// D128 wide decode geometry, including its 32 KiB shared allocation.
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 3,
        block = (64, 1, 1),
        dynamic_shared = 32768,
        dynamic_shared_alignment = 16,
        min_compute_capability = (8, 0),
    )]
    pub unsafe fn flash_attention_decode_d128(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        output: *mut u16,
        lse: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        schedule: *const ForwardSchedule,
    ) {
        static mut WORK: SharedArray<WorkTile, 1> = SharedArray::UNINIT;
        let work_slot = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WORK) };
        let smem = DynamicSharedArray::<u16>::get();
        unsafe {
            forward_grid::<true>(
                query, key, value, output, lse, problem, sequences, schedule, work_slot, smem,
            );
        }
    }
}
