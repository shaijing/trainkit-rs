//! SM8x attention gradient kernels with warp-local m16n8k16 tiles.

use cuda_host::cuda_module;

#[cuda_module]
pub mod kernels {
    use super::super::metadata::{ForwardProblem, Sequence};
    use cuda_device::async_copy::{cp_async_ca_16, cp_async_commit_group, cp_async_wait_all};
    use cuda_device::convert::{cvt_bf16x2_f32, cvt_f16x2_f32, cvt_f32x2_bf16x2, cvt_f32x2_f16x2};
    use cuda_device::float::{ex2_approx_f32, fma_rn_f32, tanh_approx_f32};
    use cuda_device::wmma::{
        ldmatrix_x2, ldmatrix_x2_trans, ldmatrix_x4, ldmatrix_x4_trans, mma_m16n8k16_f32_bf16,
        mma_m16n8k16_f32_f16,
    };
    use cuda_device::{SharedArray, kernel, launch_bounds, launch_contract, ptx_asm, thread, warp};

    const WARP: u32 = 32;
    const TILE: u32 = 16;
    const WARPS_PER_BLOCK: u32 = 4;
    const CHANNEL_SLAB: usize = 64;
    const CHANNEL_TILES: usize = CHANNEL_SLAB / 8;
    const FUSED_DIM: usize = 128;
    const FUSED_Q: usize = 16;
    const FUSED_K: usize = 32;
    const FUSED_SMEM: usize = 2 * (FUSED_K + FUSED_Q) * FUSED_DIM + 2 * FUSED_Q * FUSED_K;

    #[derive(Clone, Copy)]
    struct Rows {
        data: *const u16,
        offset: usize,
        stride: usize,
        len: u32,
    }

    #[derive(Clone, Copy)]
    struct Lane {
        top: u32,
        bottom: u32,
        pair: u32,
    }

    #[inline(always)]
    fn lane() -> Lane {
        let lane = thread::threadIdx_x() % WARP;
        let top = lane / 4;
        Lane {
            top,
            bottom: top + 8,
            pair: (lane % 4) * 2,
        }
    }

    #[inline(always)]
    fn pack(low: u16, high: u16) -> u32 {
        u32::from(low) | (u32::from(high) << 16)
    }

    #[inline(always)]
    fn narrow(low: f32, high: f32, bf16: bool) -> u32 {
        if bf16 {
            cvt_bf16x2_f32(low, high)
        } else {
            cvt_f16x2_f32(low, high)
        }
    }

    #[inline(always)]
    fn widen(low: u16, high: u16, bf16: bool) -> (f32, f32) {
        if bf16 {
            cvt_f32x2_bf16x2(pack(low, high))
        } else {
            cvt_f32x2_f16x2(pack(low, high))
        }
    }

    #[inline(always)]
    fn mma(acc: [f32; 4], a: [u32; 4], b: [u32; 2], bf16: bool) -> [f32; 4] {
        // Each calling branch is uniform across the warp.
        unsafe {
            if bf16 {
                mma_m16n8k16_f32_bf16(acc, a, b)
            } else {
                mma_m16n8k16_f32_f16(acc, a, b)
            }
        }
    }

    impl Rows {
        #[inline(always)]
        fn index(self, row: u32, channel: u32) -> usize {
            self.offset + row as usize * self.stride + channel as usize
        }

        #[inline(always)]
        unsafe fn pair(self, row: u32, col: u32, dim: u32) -> u32 {
            if row >= self.len || col >= dim {
                return 0;
            }
            unsafe {
                let ptr = self.data.add(self.index(row, col));
                if ptr as usize & 3 == 0 {
                    *ptr.cast()
                } else {
                    pack(*ptr, *ptr.add(1))
                }
            }
        }

        #[inline(always)]
        unsafe fn rows_pair(self, row: u32, col: u32) -> u32 {
            let mut values = [0; 2];
            for i in 0..2 {
                thread::__unroll_config::<0>();
                let row = row + i as u32;
                if row < self.len {
                    values[i] = unsafe { *self.data.add(self.index(row, col)) };
                }
            }
            pack(values[0], values[1])
        }
    }

    #[inline(always)]
    fn query_rows(
        dout: *const u16,
        stride: [u64; 3],
        p: &ForwardProblem,
        seq: &Sequence,
        batch: u32,
        head: u32,
    ) -> Rows {
        Rows {
            data: dout,
            offset: ForwardProblem::kv_offset(
                stride,
                if p.packed_q == 0 { batch } else { 0 },
                seq.q_start,
                head,
            ),
            stride: stride[1] as usize,
            len: seq.q_len,
        }
    }

    /// One cooperative FP32 reduction per O/dO row. Stats follow LSE layout.
    ///
    /// # Safety
    /// The caller supplies the validated Q metadata, output buffers and a
    /// stats allocation as long as LSE. Grid is (ceil(max_q/4), Hq, B).
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1), min_compute_capability = (8, 0))]
    pub unsafe fn backward_preprocess(
        output: *const u16,
        dout: *const u16,
        lse: *const f32,
        stats: *mut [f32; 2],
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        dout_batch_stride: u64,
        dout_row_stride: u64,
        dout_head_stride: u64,
    ) {
        let tid = thread::threadIdx_x();
        let lane = tid % WARP;
        let q = thread::blockIdx_x() * WARPS_PER_BLOCK + tid / WARP;
        let head = thread::blockIdx_y();
        let batch = thread::blockIdx_z();
        unsafe {
            let p = &*problem;
            let seq = &*sequences.add(batch as usize);
            if q >= seq.q_len {
                return;
            }
            let rows = query_rows(
                dout,
                [dout_batch_stride, dout_row_stride, dout_head_stride],
                p,
                seq,
                batch,
                head,
            );
            let oi = p.o_offset(seq, batch, q, head);
            let di = rows.index(q, 0);
            let mut correction = 0.0_f32;
            let mut col = lane * 2;
            while col < p.head_dim {
                let c = col as usize;
                let (a, b) = widen(*output.add(oi + c), *output.add(oi + c + 1), p.dtype != 0);
                let (da, db) = widen(*dout.add(di + c), *dout.add(di + c + 1), p.dtype != 0);
                correction = fma_rn_f32(a, da, correction);
                correction = fma_rn_f32(b, db, correction);
                col += WARP * 2;
            }
            correction = warp::reduce_sum_f32(correction);
            if lane == 0 {
                let index = p.lse_offset(seq, batch, q, head);
                *stats.add(index) = [correction, *lse.add(index) * core::f32::consts::LOG2_E];
            }
        }
    }

    /// The two N8 MMAs produce a complete per-warp M16/N16 tile. A and B
    /// specify sequences of row-major vectors and this computes A * B^T.
    #[inline(always)]
    unsafe fn dot_tile(
        a: Rows,
        b: Rows,
        first_a: u32,
        first_b: u32,
        lane: Lane,
        p: &ForwardProblem,
    ) -> [[f32; 4]; 2] {
        let mut result = [[0.0; 4]; 2];
        let top = first_a + lane.top;
        let bottom = first_a + lane.bottom;
        let left = first_b + lane.top;
        let right = first_b + lane.bottom;
        let mut first_col = 0;
        while first_col < p.head_dim {
            let col = first_col + lane.pair;
            let a_frag = unsafe {
                [
                    a.pair(top, col, p.head_dim),
                    a.pair(bottom, col, p.head_dim),
                    a.pair(top, col + 8, p.head_dim),
                    a.pair(bottom, col + 8, p.head_dim),
                ]
            };
            unsafe {
                result[0] = mma(
                    result[0],
                    a_frag,
                    [
                        b.pair(left, col, p.head_dim),
                        b.pair(left, col + 8, p.head_dim),
                    ],
                    p.dtype != 0,
                );
                result[1] = mma(
                    result[1],
                    a_frag,
                    [
                        b.pair(right, col, p.head_dim),
                        b.pair(right, col + 8, p.head_dim),
                    ],
                    p.dtype != 0,
                );
            }
            first_col += TILE;
        }
        result
    }

    #[inline(always)]
    unsafe fn softmax_term(
        dot: f32,
        d_probability: f32,
        q: u32,
        k: u32,
        stats: *const [f32; 2],
        p: &ForwardProblem,
        seq: &Sequence,
    ) -> (f32, f32) {
        if !p.allows(seq, q, k) {
            return (0.0, 0.0);
        }
        let [correction, lse_log2] = unsafe { *stats.add(q as usize) };
        let score = dot * p.scale;
        let (score, derivative) = if p.softcap > 0.0 {
            let t = tanh_approx_f32(score / p.softcap);
            (p.softcap * t, (1.0 - t * t).max(0.0))
        } else {
            (score, 1.0)
        };
        let probability = ex2_approx_f32(score * core::f32::consts::LOG2_E - lse_log2);
        let d_score = probability * (d_probability - correction) * derivative;
        (probability, d_score)
    }

    #[inline(always)]
    unsafe fn terms<const Q_STATIONARY: bool>(
        a: Rows,
        b: Rows,
        da: Rows,
        db: Rows,
        first_a: u32,
        first_b: u32,
        lane: Lane,
        stats: *const [f32; 2],
        p: &ForwardProblem,
        seq: &Sequence,
    ) -> ([u32; 4], [u32; 4]) {
        let scores = unsafe { dot_tile(a, b, first_a, first_b, lane, p) };
        let grad_prob = unsafe { dot_tile(da, db, first_a, first_b, lane, p) };
        let mut probability = [0; 4];
        let mut grad_score = [0; 4];
        for half in 0..2 {
            thread::__unroll_config::<0>();
            for part in 0..2 {
                thread::__unroll_config::<0>();
                let row = first_a + lane.top + part as u32 * 8;
                let col = first_b + lane.pair + half as u32 * 8;
                let idx = part * 2;
                let (q, k) = if Q_STATIONARY { (row, col) } else { (col, row) };
                let (q1, k1) = if Q_STATIONARY { (q, k + 1) } else { (q + 1, k) };
                let (p0, ds0) = unsafe {
                    softmax_term(scores[half][idx], grad_prob[half][idx], q, k, stats, p, seq)
                };
                let (p1, ds1) = unsafe {
                    softmax_term(
                        scores[half][idx + 1],
                        grad_prob[half][idx + 1],
                        q1,
                        k1,
                        stats,
                        p,
                        seq,
                    )
                };
                probability[half * 2 + part] = narrow(p0, p1, p.dtype != 0);
                grad_score[half * 2 + part] = narrow(ds0, ds1, p.dtype != 0);
            }
        }
        (probability, grad_score)
    }

    #[inline(always)]
    unsafe fn accumulate(
        accum: &mut [[f32; 4]; CHANNEL_TILES],
        a: [u32; 4],
        b: Rows,
        first_b: u32,
        first_channel: u32,
        lane: Lane,
        p: &ForwardProblem,
    ) {
        for tile in 0..CHANNEL_TILES {
            thread::__unroll_config::<0>();
            let n = first_channel + tile as u32 * 8;
            if n < p.head_dim {
                let row = first_b + lane.pair;
                let col = n + lane.top;
                let b_frag = unsafe { [b.rows_pair(row, col), b.rows_pair(row + 8, col)] };
                accum[tile] = mma(accum[tile], a, b_frag, p.dtype != 0);
            }
        }
    }

    #[inline(always)]
    unsafe fn store(
        dst: *mut f32,
        accum: &[[f32; 4]; CHANNEL_TILES],
        layout: Rows,
        first_row: u32,
        first_channel: u32,
        lane: Lane,
        dim: u32,
        scale: f32,
    ) {
        let rows = [first_row + lane.top, first_row + lane.bottom];
        for tile in 0..CHANNEL_TILES {
            thread::__unroll_config::<0>();
            let col = first_channel + tile as u32 * 8 + lane.pair;
            if col < dim {
                for part in 0..2 {
                    thread::__unroll_config::<0>();
                    if rows[part] < layout.len {
                        let i = layout.index(rows[part], col);
                        unsafe {
                            *dst.add(i) = accum[tile][part * 2] * scale;
                            *dst.add(i + 1) = accum[tile][part * 2 + 1] * scale;
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn tile_coords(p: &ForwardProblem) -> (u32, u32) {
        let slabs = p.head_dim.div_ceil(CHANNEL_SLAB as u32);
        let block = thread::blockIdx_x();
        let row = (block / slabs * WARPS_PER_BLOCK + thread::threadIdx_x() / WARP) * TILE;
        (row, block % slabs * CHANNEL_SLAB as u32)
    }

    /// One warp owns each Q tile and channel slab. It walks K tiles in
    /// ascending logical order and writes a disjoint FP32 dQ slice.
    ///
    /// # Safety
    /// Operands, strides and stats must cover the forward descriptors and
    /// the dQ workspace must be writable and disjoint. Grid X enumerates
    /// ceil(max_q/64) * ceil(d/64) tiles, with Y=Hq and Z=B.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1), min_compute_capability = (8, 0))]
    pub unsafe fn backward_query(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        dout: *const u16,
        stats: *const [f32; 2],
        dq: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        dout_batch_stride: u64,
        dout_row_stride: u64,
        dout_head_stride: u64,
        dq_batch_stride: u64,
        dq_row_stride: u64,
        dq_head_stride: u64,
    ) {
        let head = thread::blockIdx_y();
        let batch = thread::blockIdx_z();
        unsafe {
            let p = &*problem;
            let seq = &*sequences.add(batch as usize);
            let (first_q, first_col) = tile_coords(p);
            if first_q >= seq.q_len || seq.k_len == 0 {
                return;
            }
            let kh = head / (p.num_heads / p.num_kv_heads);
            let q = Rows {
                data: query,
                offset: p.q_offset(seq, batch, 0, head),
                stride: p.q_strides[1] as usize,
                len: seq.q_len,
            };
            let k = Rows {
                data: key,
                offset: p.k_offset(seq, 0, kh),
                stride: p.k_strides[1] as usize,
                len: seq.k_len,
            };
            let v = Rows {
                data: value,
                offset: p.v_offset(seq, 0, kh),
                stride: p.v_strides[1] as usize,
                len: seq.k_len,
            };
            let dout = query_rows(
                dout,
                [dout_batch_stride, dout_row_stride, dout_head_stride],
                p,
                seq,
                batch,
                head,
            );
            let stats = stats.add(p.lse_offset(seq, batch, 0, head));
            let lane = lane();
            let (k_start, _) = p.row_bounds(seq, first_q);
            let (_, k_end) = p.row_bounds(seq, (first_q + TILE - 1).min(seq.q_len - 1));
            let mut first_k = k_start / TILE * TILE;
            let mut accum = [[0.0; 4]; CHANNEL_TILES];
            while first_k < k_end {
                let (_, ds) = terms::<true>(q, k, dout, v, first_q, first_k, lane, stats, p, seq);
                accumulate(&mut accum, ds, k, first_k, first_col, lane, p);
                first_k += TILE;
            }
            let dq_layout = query_rows(
                core::ptr::null(),
                [dq_batch_stride, dq_row_stride, dq_head_stride],
                p,
                seq,
                batch,
                head,
            );
            store(
                dq, &accum, dq_layout, first_q, first_col, lane, p.head_dim, p.scale,
            );
        }
    }

    /// For all K rows in this tile derive a conservative Q interval
    /// by inverting the rectangular, bottom-right aligned window.
    #[inline(always)]
    fn query_bounds(p: &ForwardProblem, seq: &Sequence, first_k: u32) -> (u32, u32) {
        let shift = i64::from(seq.k_len) - i64::from(seq.q_len);
        let last_k = (first_k + TILE).min(seq.k_len) - 1;
        let right = if p.causal != 0 { 0 } else { p.window_right };
        let start = if right < 0 {
            0
        } else {
            i64::from(first_k) - shift - i64::from(right)
        };
        let end = if p.window_left < 0 {
            i64::from(seq.q_len)
        } else {
            i64::from(last_k) - shift + i64::from(p.window_left) + 1
        };
        (
            start.clamp(0, i64::from(seq.q_len)) as u32,
            end.clamp(0, i64::from(seq.q_len)) as u32,
        )
    }

    /// Each K/V tile and channel slab owns its FP32 gradients. Reductions
    /// visit GQA heads and query tiles in ascending order; the warp's MMA
    /// specifies lane order within a tile. No atomics depend on CTA order.
    ///
    /// # Safety
    /// Same operand contract as backward_query. The caller supplies
    /// disjoint dK and dV workspaces and descriptors without KV page/remap.
    /// Grid X=ceil(max_k/64) * ceil(d/64), Y=Hkv and Z=B.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1), min_compute_capability = (8, 0))]
    pub unsafe fn backward_kv(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        dout: *const u16,
        stats: *const [f32; 2],
        dk: *mut f32,
        dv: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        dout_batch_stride: u64,
        dout_row_stride: u64,
        dout_head_stride: u64,
        dk_batch_stride: u64,
        dk_row_stride: u64,
        dk_head_stride: u64,
        dv_batch_stride: u64,
        dv_row_stride: u64,
        dv_head_stride: u64,
    ) {
        let kv_head = thread::blockIdx_y();
        let batch = thread::blockIdx_z();
        unsafe {
            let p = &*problem;
            let seq = &*sequences.add(batch as usize);
            let (first_k, first_col) = tile_coords(p);
            if first_k >= seq.k_len || seq.q_len == 0 {
                return;
            }
            let group = p.num_heads / p.num_kv_heads;
            let k = Rows {
                data: key,
                offset: p.k_offset(seq, 0, kv_head),
                stride: p.k_strides[1] as usize,
                len: seq.k_len,
            };
            let v = Rows {
                data: value,
                offset: p.v_offset(seq, 0, kv_head),
                stride: p.v_strides[1] as usize,
                len: seq.k_len,
            };
            let (q_start, q_end) = query_bounds(p, seq, first_k);
            let lane = lane();
            let mut dk_accum = [[0.0; 4]; CHANNEL_TILES];
            let mut dv_accum = [[0.0; 4]; CHANNEL_TILES];
            for head in kv_head * group..(kv_head + 1) * group {
                let q = Rows {
                    data: query,
                    offset: p.q_offset(seq, batch, 0, head),
                    stride: p.q_strides[1] as usize,
                    len: seq.q_len,
                };
                let dout = query_rows(
                    dout,
                    [dout_batch_stride, dout_row_stride, dout_head_stride],
                    p,
                    seq,
                    batch,
                    head,
                );
                let stats = stats.add(p.lse_offset(seq, batch, 0, head));
                let mut first_q = q_start / TILE * TILE;
                while first_q < q_end {
                    let (prob, ds) =
                        terms::<false>(k, q, v, dout, first_k, first_q, lane, stats, p, seq);
                    accumulate(&mut dk_accum, ds, q, first_q, first_col, lane, p);
                    accumulate(&mut dv_accum, prob, dout, first_q, first_col, lane, p);
                    first_q += TILE;
                }
            }
            let grad_layout = |strides: [u64; 3]| Rows {
                data: core::ptr::null(),
                offset: ForwardProblem::kv_offset(strides, seq.kv_batch, seq.k_start, kv_head),
                stride: strides[1] as usize,
                len: seq.k_len,
            };
            let dk_layout = grad_layout([dk_batch_stride, dk_row_stride, dk_head_stride]);
            let dv_layout = grad_layout([dv_batch_stride, dv_row_stride, dv_head_stride]);
            store(
                dk, &dk_accum, dk_layout, first_k, first_col, lane, p.head_dim, p.scale,
            );
            store(
                dv, &dv_accum, dv_layout, first_k, first_col, lane, p.head_dim, 1.0,
            );
        }
    }

    #[inline(always)]
    fn fused_index<const WIDTH: usize>(row: usize, col: usize) -> usize {
        // Keep each 16-byte async-copy vector intact. The 128-wide Q/K/V/dO
        // rows use all eight bank groups across an 8-row ldmatrix operation.
        row * WIDTH + (col ^ ((row & ((WIDTH / 8 - 1) & 7)) * 8))
    }

    #[inline(always)]
    unsafe fn fused_copy<const ROWS: usize>(
        dst: *mut u16,
        src: *const u16,
        stride: usize,
        tid: usize,
    ) {
        for step in 0..(ROWS / 8) {
            thread::__unroll_config::<0>();
            let row = tid / 16 + step * 8;
            let col = (tid % 16) * 8;
            unsafe {
                cp_async_ca_16(
                    dst.add(fused_index::<FUSED_DIM>(row, col)).cast(),
                    src.add(row * stride + col).cast(),
                );
            }
        }
    }

    #[inline(always)]
    unsafe fn fused_dot<const BF16: bool>(
        qa: *const u16,
        kb: *const u16,
        k_group: usize,
        lane: usize,
    ) -> [f32; 4] {
        let mut acc = [0.0; 4];
        for tile in 0..(FUSED_DIM / 16) {
            thread::__unroll_config::<0>();
            let col = tile * 16;
            let a_idx = fused_index::<FUSED_DIM>(lane & 15, col + ((lane & 16) >> 1));
            let b_idx = fused_index::<FUSED_DIM>(k_group + (lane & 7), col + (lane & 8));
            unsafe {
                acc = mma(
                    acc,
                    ldmatrix_x4(qa.add(a_idx).cast()),
                    ldmatrix_x2(kb.add(b_idx).cast()),
                    BF16,
                );
            }
        }
        acc
    }

    #[inline(always)]
    unsafe fn fused_terms<const BF16: bool>(
        probability: *mut u16,
        grad_score: *mut u16,
        scores: [f32; 4],
        grad_prob: [f32; 4],
        stats: *const [f32; 2],
        scale: f32,
        first_q: usize,
        first_k: usize,
        k_group: usize,
        lane: usize,
    ) {
        let col = k_group + (lane % 4) * 2;
        let full_tile = first_q >= first_k + k_group + 8;
        for part in 0..2 {
            thread::__unroll_config::<0>();
            let row = lane / 4 + part * 8;
            let [correction, lse_log2] = unsafe { *stats.add(row) };
            let s = part * 2;
            let q = first_q + row;
            let k = first_k + col;
            let (p0, ds0) = if full_tile || q >= k {
                let score = scores[s] * scale;
                let prob = ex2_approx_f32(score * core::f32::consts::LOG2_E - lse_log2);
                (prob, prob * (grad_prob[s] - correction))
            } else {
                (0.0, 0.0)
            };
            let (p1, ds1) = if full_tile || q > k {
                let score = scores[s + 1] * scale;
                let prob = ex2_approx_f32(score * core::f32::consts::LOG2_E - lse_log2);
                (prob, prob * (grad_prob[s + 1] - correction))
            } else {
                (0.0, 0.0)
            };
            let idx = fused_index::<FUSED_K>(row, col);
            unsafe {
                *probability.add(idx).cast() = narrow(p0, p1, BF16);
                *grad_score.add(idx).cast() = narrow(ds0, ds1, BF16);
            }
        }
    }

    #[inline(always)]
    unsafe fn fused_add(ptr: *mut f32, value: f32) {
        // All accesses during the fused launch are atomic. Stream-ordered
        // zero-initialization and postprocessing bracket the launch. Use
        // the native reduction because LLVM's floating-point RMW lowers
        // to a CAS loop on this backend. Global red.add.f32 flushes FP32
        // subnormals, as in the CUDA reference's global atomic add.
        unsafe {
            ptx_asm!(
                "red.relaxed.gpu.global.add.f32 [%0], %1;",
                in("l") ptr as u64,
                in("f") value,
                clobber("memory"),
            );
        }
    }

    #[inline(always)]
    unsafe fn fused_main<const BF16: bool>(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        dout: *const u16,
        stats: *const [f32; 2],
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        smem: *mut u16,
        scale: f32,
        q_len: usize,
        q_stride: usize,
        kv_stride: usize,
        dout_stride: usize,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let warp = tid / 32;
        let lane = tid % 32;
        let first_k = thread::blockIdx_x() as usize * FUSED_K;
        let k_group = warp * 8;
        let (sk, sv, sq, sdo, sp, sds) = unsafe {
            let sk = smem;
            let sv = sk.add(FUSED_K * FUSED_DIM);
            let sq = sv.add(FUSED_K * FUSED_DIM);
            let sdo = sq.add(FUSED_Q * FUSED_DIM);
            let sp = sdo.add(FUSED_Q * FUSED_DIM);
            let sds = sp.add(FUSED_Q * FUSED_K);
            (sk, sv, sq, sdo, sp, sds)
        };
        // The K group stays stationary across all contributing Q tiles.
        let mut dk_accum = [[0.0; 4]; FUSED_DIM / 16];
        let mut dv_accum = [[0.0; 4]; FUSED_DIM / 16];
        let mut first_q = first_k;
        unsafe {
            fused_copy::<FUSED_K>(sk, k.add(first_k * kv_stride), kv_stride, tid);
            fused_copy::<FUSED_K>(sv, v.add(first_k * kv_stride), kv_stride, tid);
            while first_q < q_len {
                fused_copy::<FUSED_Q>(sq, q.add(first_q * q_stride), q_stride, tid);
                fused_copy::<FUSED_Q>(sdo, dout.add(first_q * dout_stride), dout_stride, tid);
                cp_async_commit_group();
                cp_async_wait_all();
                thread::sync_threads();

                let score = fused_dot::<BF16>(sq, sk, k_group, lane);
                let dp = fused_dot::<BF16>(sdo, sv, k_group, lane);
                fused_terms::<BF16>(
                    sp,
                    sds,
                    score,
                    dp,
                    stats.add(first_q),
                    scale,
                    first_q,
                    first_k,
                    k_group,
                    lane,
                );
                thread::sync_threads();

                // dK^T = Q^T dS and dV^T = dO^T P. Each warp keeps one
                // 128-channel by 8-key slice live through the Q loop.
                let stats_idx = fused_index::<FUSED_K>(lane & 15, k_group);
                let prob = ldmatrix_x2_trans(sp.add(stats_idx).cast());
                let ds = ldmatrix_x2_trans(sds.add(stats_idx).cast());
                for part in 0..(FUSED_DIM / 16) {
                    thread::__unroll_config::<0>();
                    let row = (lane & 7) + ((lane & 16) >> 1);
                    let col = part * 16 + (lane & 8);
                    let index = fused_index::<FUSED_DIM>(row, col);
                    let q = ldmatrix_x4_trans(sq.add(index).cast());
                    let dout = ldmatrix_x4_trans(sdo.add(index).cast());
                    dk_accum[part] = mma(dk_accum[part], q, ds, BF16);
                    dv_accum[part] = mma(dv_accum[part], dout, prob, BF16);
                }

                // dQ = dS K. Divide the 128 output channels over four
                // warps. Each dQ element is reduced once per 32-key CTA.
                let ds0 = ldmatrix_x4(
                    sds.add(fused_index::<FUSED_K>(lane & 15, (lane & 16) >> 1))
                        .cast(),
                );
                let ds1 = ldmatrix_x4(
                    sds.add(fused_index::<FUSED_K>(lane & 15, 16 + ((lane & 16) >> 1)))
                        .cast(),
                );
                for part in 0..4 {
                    thread::__unroll_config::<0>();
                    let channel = warp * 32 + part * 8;
                    let key0 = ldmatrix_x2_trans(
                        sk.add(fused_index::<FUSED_DIM>(lane & 15, channel)).cast(),
                    );
                    let key1 = ldmatrix_x2_trans(
                        sk.add(fused_index::<FUSED_DIM>(16 + (lane & 15), channel))
                            .cast(),
                    );
                    let acc = mma(mma([0.0; 4], ds0, key0, BF16), ds1, key1, BF16);
                    let i = (first_q + lane / 4) * q_stride + channel + (lane % 4) * 2;
                    fused_add(dq.add(i), acc[0] * scale);
                    fused_add(dq.add(i + 1), acc[1] * scale);
                    fused_add(dq.add(i + 8 * q_stride), acc[2] * scale);
                    fused_add(dq.add(i + 8 * q_stride + 1), acc[3] * scale);
                }
                // A later iteration may replace Q and dO only after all
                // consumers finish. The same barrier protects P and dS.
                thread::sync_threads();
                first_q += FUSED_Q;
            }
            let key_row = first_k + k_group + (lane % 4) * 2;
            for part in 0..(FUSED_DIM / 16) {
                thread::__unroll_config::<0>();
                let channel = part * 16 + lane / 4;
                let i = key_row * kv_stride + channel;
                let dk_acc = dk_accum[part];
                let dv_acc = dv_accum[part];
                fused_add(dk.add(i), dk_acc[0] * scale);
                fused_add(dk.add(i + kv_stride), dk_acc[1] * scale);
                fused_add(dk.add(i + 8), dk_acc[2] * scale);
                fused_add(dk.add(i + kv_stride + 8), dk_acc[3] * scale);
                fused_add(dv.add(i), dv_acc[0]);
                fused_add(dv.add(i + kv_stride), dv_acc[1]);
                fused_add(dv.add(i + 8), dv_acc[2]);
                fused_add(dv.add(i + kv_stride + 8), dv_acc[3]);
            }
        }
    }

    /// Dense, equal-length D128 causal backward. One block owns a key tile
    /// and one query head, sharing probability and score gradients across
    /// the dQ, dK and dV MMAs.
    ///
    /// # Safety
    /// Operands and zeroed FP32 gradient workspaces follow validated,
    /// contiguous, unmasked-except-causal B/S/H/D layouts, with Q=K a
    /// multiple of 32. Grid is (K/32, Hq, B). dO follows Q's dense strides.
    #[kernel]
    #[launch_bounds(128)]
    #[launch_contract(domain = 3, block = (128, 1, 1), min_compute_capability = (8, 0))]
    pub unsafe fn backward_fused_d128(
        query: *const u16,
        key: *const u16,
        value: *const u16,
        dout: *const u16,
        stats: *const [f32; 2],
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
        problem: *const ForwardProblem,
        sequences: *const Sequence,
        dout_row_stride: u64,
    ) {
        static mut STAGE: SharedArray<u16, FUSED_SMEM, 16> = SharedArray::UNINIT;
        let head = thread::blockIdx_y();
        let batch = thread::blockIdx_z();
        unsafe {
            let p = &*problem;
            let seq = &*sequences.add(batch as usize);
            let kh = head / (p.num_heads / p.num_kv_heads);
            let qi = p.q_offset(seq, batch, 0, head);
            let ki = p.k_offset(seq, 0, kh);
            let vi = p.v_offset(seq, 0, kh);
            let si = p.lse_offset(seq, batch, 0, head);
            let smem = SharedArray::as_raw_mut_ptr(&raw mut STAGE);
            let q_len = seq.q_len as usize;
            let q_stride = p.q_strides[1] as usize;
            let kv_stride = p.k_strides[1] as usize;
            let dout_stride = dout_row_stride as usize;
            macro_rules! run {
                ($bf16:literal) => {
                    fused_main::<$bf16>(
                        query.add(qi),
                        key.add(ki),
                        value.add(vi),
                        dout.add(qi),
                        stats.add(si),
                        dq.add(qi),
                        dk.add(ki),
                        dv.add(vi),
                        smem,
                        p.scale,
                        q_len,
                        q_stride,
                        kv_stride,
                        dout_stride,
                    )
                };
            }
            if p.dtype != 0 {
                run!(true);
            } else {
                run!(false);
            }
        }
    }

    /// Cast logical FP32 gradient elements to the input dtype. Zero-initialized
    /// workspace ensures skipped physical rows have zero gradients.
    ///
    /// # Safety
    /// Both workspace and output must cover the supplied non-overlapping
    /// layout in elements. Each thread owns one logical output element.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1), min_compute_capability = (8, 0))]
    pub unsafe fn backward_postprocess(
        workspace: *const f32,
        output: *mut u16,
        elements: u64,
        rows: u64,
        heads: u64,
        dim: u64,
        batch_stride: u64,
        row_stride: u64,
        head_stride: u64,
        dtype: u32,
    ) {
        let idx = u64::from(thread::blockIdx_x()) * 256 + u64::from(thread::threadIdx_x());
        if idx >= elements {
            return;
        }
        let offset =
            if head_stride == dim && row_stride == heads * dim && batch_stride == rows * row_stride
            {
                idx
            } else {
                let channel = idx % dim;
                let idx = idx / dim;
                let head = idx % heads;
                let idx = idx / heads;
                let row = idx % rows;
                let batch = idx / rows;
                batch * batch_stride + row * row_stride + head * head_stride + channel
            } as usize;
        unsafe {
            *output.add(offset) = narrow(*workspace.add(offset), 0.0, dtype != 0) as u16;
        }
    }
}
