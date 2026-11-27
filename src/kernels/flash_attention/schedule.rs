//! SM8x launch scheduling and the FP32 Split-KV workspace.

use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Context, Result, ensure};
use cuda_core::{
    AllocationLease, CudaContext, CudaStream, DeviceBuffer, LaunchConfig3D, completion, memory,
};

use super::lowp::LowpDType;
use super::metadata::{ForwardProblem, Sequence};
use super::schedule_kernel::{CombineProblem, kernels};

pub(crate) const LOGICAL_QUERY_TILE: u32 = 128;
pub(crate) const KEY_MICROTILE: u32 = 16;
pub(crate) const DECODE_KEY_STAGE: u32 = 2 * KEY_MICROTILE;
pub(crate) const STAGE_QUERY: u32 = 1;
pub(crate) const VECTOR_OUTPUT: u32 = 2;
pub(crate) const DECODE_WIDE_KV: u32 = 4;
pub(crate) const DECODE_BALANCED_SPLITS: u32 = 8;
pub(crate) const MAX_SPLITS: u32 = 256;
const MAX_AUTO_SPLITS: u32 = 128;
const VARLEN_BATCHES_PER_PREPARE_CTA: usize = 992;
const L2_SWIZZLE_BUDGET: u64 = 8 * 1024 * 1024;
const L2_SPLIT_BUDGET: u64 = 50 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default)]
pub struct ScheduleOptions {
    /// None or zero selects the SM8x occupancy heuristic. Explicit values
    /// bound the exposed splits. A single exposed split may use private
    /// reductions for long-cache decode.
    pub num_splits: Option<u32>,
    /// SMs set aside for other work. Must leave at least one SM available.
    pub sm_margin: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScheduleBatch {
    pub(crate) end: u32,
    pub(crate) batch: u32,
    pub(crate) q_tiles: u32,
    pub(crate) splits: u32,
    pub(crate) head_chunk: u32,
}

// SAFETY: C-layout scalar-only metadata.
unsafe impl cuda_core::DeviceCopy for ScheduleBatch {}

/// Device addresses are stored as inert u64 values. The launch workspace
/// owns every pointed-to allocation until the forward and combine complete.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ForwardSchedule {
    pub(crate) batch_order: u64,
    pub(crate) split_counts: u64,
    pub(crate) semaphore: u64,
    pub(crate) partial_output: u64,
    pub(crate) partial_lse: u64,
    pub(crate) lse_elements: u64,
    pub(crate) task_count: u32,
    pub(crate) splits: u32,
    pub(crate) key_tile: u32,
    pub(crate) head_groups: u32,
    pub(crate) stages: u32,
    pub(crate) geometry_flags: u32,
}

// SAFETY: The descriptor only contains plain integers and does not own the
// allocations behind the addresses.
unsafe impl cuda_core::DeviceCopy for ForwardSchedule {}

#[derive(Clone, Copy)]
pub(crate) struct WorkTile {
    pub(crate) batch: u32,
    pub(crate) head_group: u32,
    pub(crate) q_tile: u32,
    pub(crate) split: u32,
    pub(crate) splits: u32,
}

impl ForwardSchedule {
    /// Map a persistent CTA ticket to one tile, using the exclusive prefix of
    /// per-batch work counts to skip empty entries and avoid a per-tile table.
    ///
    /// # Safety
    /// The batch table must cover batch_size readable entries, and ticket
    /// must be smaller than task_count.
    #[inline(always)]
    pub(crate) unsafe fn work_tile(&self, batch_size: u32, ticket: u32) -> WorkTile {
        let table = self.batch_order as *const ScheduleBatch;
        let mut lo = 0;
        let mut hi = batch_size;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ticket < unsafe { (*table.add(mid as usize)).end } {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let item = unsafe { *table.add(lo as usize) };
        let start = if lo == 0 {
            0
        } else {
            unsafe { (*table.add(lo as usize - 1)).end }
        };
        let relative = ticket - start;
        let (head_group, q_tile, split) = if item.head_chunk != 0 && item.splits == 1 {
            let chunk_tiles = item.q_tiles * item.head_chunk;
            let first_head = (relative / chunk_tiles) * item.head_chunk;
            let head_count = item.head_chunk.min(self.head_groups - first_head);
            let offset = relative % chunk_tiles;
            (
                first_head + offset % head_count,
                item.q_tiles - 1 - offset / head_count,
                0,
            )
        } else {
            let head_and_split = relative / item.q_tiles;
            let row = relative % item.q_tiles;
            let q_tile = if item.head_chunk == 0 {
                row
            } else {
                item.q_tiles - 1 - row
            };
            (
                head_and_split / item.splits,
                q_tile,
                head_and_split % item.splits,
            )
        };
        WorkTile {
            batch: item.batch,
            head_group,
            q_tile,
            split,
            splits: item.splits,
        }
    }
}

struct Workspace {
    descriptor: DeviceBuffer<ForwardSchedule>,
    _batch_order: DeviceBuffer<ScheduleBatch>,
    _device_split_counts: DeviceBuffer<u32>,
    semaphore: DeviceBuffer<u32>,
    partial_output: DeviceBuffer<f32>,
    partial_lse: DeviceBuffer<f32>,
}

/// Immutable schedule and reusable workspace for a validated attention plan.
/// A plan serializes host submission and protects scratch buffers from
/// simultaneous use on different CUDA streams.
pub struct SchedulerMetadata {
    workspace: Arc<Workspace>,
    submission: Mutex<()>,
    grid: (u32, u32, u32),
    split_counts: Vec<u32>,
    splits: u32,
    combine_rows_per_batch: u32,
    persistent: bool,
    geometry: ForwardGeometry,
}

impl SchedulerMetadata {
    /// Global split allocation count, which bounds the per-sequence values.
    pub fn num_splits(&self) -> u32 {
        self.splits
    }

    /// Effective split counts in original batch order.
    pub fn splits_per_sequence(&self) -> &[u32] {
        &self.split_counts
    }

    /// The sizes of the FP32 partial output and LSE buffers, respectively.
    /// Dense partials use [split, B, H, S, D] and [split, B, H, S].
    /// Packed Q uses [split, H, total_q, D] and [split, H, total_q].
    pub fn partial_elements(&self) -> Option<[usize; 2]> {
        (self.splits > 1 && !self.workspace.partial_lse.is_empty()).then(|| {
            [
                self.workspace.partial_output.len(),
                self.workspace.partial_lse.len(),
            ]
        })
    }

    pub fn uses_persistent_scheduler(&self) -> bool {
        self.persistent
    }

    pub(crate) fn grid(&self) -> (u32, u32, u32) {
        self.grid
    }

    pub(crate) fn block_threads(&self) -> u32 {
        self.geometry.block_threads
    }

    pub(super) fn uses_wide_decode(&self) -> bool {
        self.geometry.flags & DECODE_WIDE_KV != 0
    }

    pub(crate) fn shared_bytes(&self) -> u32 {
        self.geometry.shared_bytes
    }

    pub(crate) fn begin(&self, stream: &CudaStream) -> Result<ScheduledLaunch<'_>> {
        let _submission = self.submission.lock().unwrap_or_else(|e| e.into_inner());
        let workspace = &self.workspace;
        ensure!(
            workspace.descriptor.context().as_ref() == stream.context().as_ref(),
            "scheduler metadata and stream must share a CUDA context"
        );
        let mut leases = Vec::with_capacity(3);
        for storage in [
            workspace.semaphore.storage(),
            workspace.partial_output.storage(),
            workspace.partial_lse.storage(),
        ] {
            if storage.len_bytes() != 0 {
                leases.push(storage.acquire(stream, true, false)?);
            }
        }
        if self.persistent {
            stream.context().bind_to_thread()?;
            // SAFETY: The per-plan lease serializes semaphore use. The reset
            // is enqueued before any CTA on this same stream can read it.
            unsafe {
                memory::memset_d8_async(
                    workspace.semaphore.cu_deviceptr(),
                    0,
                    size_of::<u32>(),
                    stream.cu_stream(),
                )?;
            }
        }
        Ok(ScheduledLaunch {
            workspace: workspace.clone(),
            leases,
            _submission,
            combine_rows_per_batch: self.combine_rows_per_batch,
        })
    }
}

pub(crate) struct ScheduledLaunch<'a> {
    workspace: Arc<Workspace>,
    leases: Vec<AllocationLease>,
    _submission: MutexGuard<'a, ()>,
    combine_rows_per_batch: u32,
}

impl ScheduledLaunch<'_> {
    pub(crate) fn device_ptr(&self) -> *const ForwardSchedule {
        self.workspace.descriptor.cu_deviceptr() as *const ForwardSchedule
    }

    /// Copy the partials while the per-plan submission guard and workspace
    /// leases are held. Only effective query rows and split indices below
    /// splits_per_sequence()[batch] have defined partial contents.
    pub(crate) fn copy_partials(
        &self,
        stream: &CudaStream,
        output: &mut DeviceBuffer<f32>,
        lse: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        let src_o = &self.workspace.partial_output;
        let src_l = &self.workspace.partial_lse;
        ensure!(
            !src_l.is_empty(),
            "attention did not produce split partials"
        );
        ensure!(
            output.len() >= src_o.len() && lse.len() >= src_l.len(),
            "incorrect split partial buffer lengths"
        );
        ensure!(
            output.storage().allocation_id() != lse.storage().allocation_id(),
            "split partial output and LSE must be disjoint"
        );
        let leases = [
            output.storage().acquire(stream, true, false)?,
            lse.storage().acquire(stream, true, false)?,
        ];
        stream.context().bind_to_thread()?;
        // SAFETY: The buffers have the same verified counts and context,
        // with private workspace reads and destination writes leased until
        // the copies complete. Forward and combine were queued on this stream.
        let submitted = unsafe {
            memory::memcpy_dtod_async(
                output.cu_deviceptr(),
                src_o.cu_deviceptr(),
                src_o.num_bytes(),
                stream.cu_stream(),
            )
            .and_then(|()| {
                memory::memcpy_dtod_async(
                    lse.cu_deviceptr(),
                    src_l.cu_deviceptr(),
                    src_l.num_bytes(),
                    stream.cu_stream(),
                )
            })
        };
        let [output_lease, lse_lease] = leases;
        let retained = output_lease.retain_until_complete(stream);
        let retained_lse = lse_lease.retain_until_complete(stream);
        submitted?;
        retained?;
        retained_lse?;
        Ok(())
    }

    pub(crate) fn retain_until_complete(self, stream: &CudaStream) -> Result<()> {
        let mut retained = completion::retain_until_complete(self.workspace, stream);
        for lease in self.leases {
            retained = retained.and(lease.retain_until_complete(stream));
        }
        Ok(retained?)
    }
}

fn local_mask(problem: &ForwardProblem) -> bool {
    problem.causal == 0
        && (problem.window_left >= 0 || problem.window_right >= 0 || problem.attention_chunk > 0)
}

/// Reference SM89 logical N tiles. The device MMAs stream these in K16
/// microtiles, but the split heuristic and partitioning use the logical tile.
fn logical_key_tile(problem: &ForwardProblem, varlen_split: bool, append_kv: bool) -> u32 {
    let local = local_mask(problem);
    match problem.head_dim {
        1..=64 if varlen_split => 80,
        1..=64 if local => 96,
        1..=64 => 112,
        65..=96 if varlen_split || local => 48,
        65..=96 => 64,
        97..=128 if local => 96,
        97..=128 if varlen_split => 112,
        97..=128 => 128,
        129..=192 if append_kv || local || varlen_split || problem.page_size != 0 => 64,
        129..=192 => 96,
        _ if append_kv => 32,
        _ if varlen_split || local => 48,
        _ => 64,
    }
}

struct ForwardGeometry {
    block_threads: u32,
    query_tile: u32,
    stages: u32,
    flags: u32,
    shared_bytes: u32,
}

fn forward_geometry(
    problem: &ForwardProblem,
    query_groups: u32,
    varlen_split: bool,
    append_kv: bool,
    sm89: bool,
) -> ForwardGeometry {
    let bucket = match problem.head_dim {
        1..=64 => 64,
        65..=96 => 96,
        97..=128 => 128,
        129..=192 => 192,
        _ => 256,
    };
    let short_decode = u64::from(problem.max_seqlen_q) * u64::from(query_groups) <= 16
        && (problem.max_seqlen_k > 128 || problem.page_size != 0 || append_kv);
    let stage_query = !short_decode
        && (bucket <= 96
            || (bucket == 192 && logical_key_tile(problem, varlen_split, append_kv) == 64)
            || (bucket == 256 && append_kv));
    let block_threads = if short_decode && bucket <= 128 {
        32
    } else if short_decode || (stage_query && bucket == 256) {
        // A 32-row D256 Q tile leaves room for the K/V stage and the
        // scheduler's static shared storage within the portable limit.
        64
    } else if bucket <= 96 || stage_query {
        128
    } else {
        256
    };
    // The second warp of wide D128 decode cooperates on K/V copies;
    // query tile sizes are derived from the number of MMA warps.
    let query_tile = block_threads / 2;
    let stages = if problem.max_seqlen_k <= KEY_MICROTILE || (stage_query && bucket >= 192) {
        1
    } else {
        2
    };
    let vector_output = !short_decode && bucket <= 128;
    let wide_kv = sm89 && short_decode && problem.head_dim == 128 && problem.max_seqlen_k > 128;
    let physical_key_tile = if wide_kv {
        DECODE_KEY_STAGE
    } else {
        KEY_MICROTILE
    };
    let kv_bytes = stages * 2 * physical_key_tile * bucket * 2;
    let tile_bytes = query_tile * bucket * 2;
    let query_bytes = if stage_query { tile_bytes } else { 0 };
    let output_bytes = if vector_output { tile_bytes } else { 0 };
    ForwardGeometry {
        block_threads: if wide_kv { 64 } else { block_threads },
        query_tile,
        stages,
        flags: (if stage_query { STAGE_QUERY } else { 0 })
            | (if vector_output { VECTOR_OUTPUT } else { 0 })
            | (if wide_kv { DECODE_WIDE_KV } else { 0 }),
        shared_bytes: (kv_bytes + query_bytes).max(output_bytes),
    }
}

fn automatic_splits(problem: &ForwardProblem, sms: u32, varlen: bool, append_kv: bool) -> u32 {
    if problem.max_seqlen_q == 0 || problem.max_seqlen_k == 0 || problem.batch_size == 0 {
        return 1;
    }
    let kv_len = u64::from(problem.max_seqlen_k);
    let group = problem.num_heads / problem.num_kv_heads;
    let q_tiles = (u64::from(problem.max_seqlen_q) * u64::from(group))
        .div_ceil(u64::from(LOGICAL_QUERY_TILE));
    let total_q_tiles = u64::from(if varlen { 1 } else { problem.batch_size })
        * u64::from(problem.num_kv_heads)
        * q_tiles;
    let local = local_mask(problem);
    if total_q_tiles as f32 >= 0.8 * sms as f32 {
        let kv_bytes = kv_len * u64::from(problem.head_dim) * 4;
        return if kv_bytes > L2_SPLIT_BUDGET
            && q_tiles >= u64::from(sms) * 2
            && problem.causal == 0
            && !local
        {
            kv_bytes
                .div_ceil(L2_SPLIT_BUDGET)
                .min(u64::from(MAX_AUTO_SPLITS)) as u32
        } else {
            1
        };
    }

    let k_loaded = if local {
        let left = if problem.window_left < 0 {
            kv_len
        } else {
            problem.window_left as u64
        };
        let right = if problem.window_right < 0 {
            u64::from(problem.max_seqlen_q)
        } else {
            problem.window_right as u64
        };
        kv_len.min(left + right + 1 + u64::from(LOGICAL_QUERY_TILE))
    } else {
        kv_len
    };
    let n_tiles = k_loaded.div_ceil(u64::from(logical_key_tile(problem, varlen, append_kv))) as u32;
    if n_tiles <= 4 {
        return 1;
    }

    let efficiency = |splits| {
        let waves = total_q_tiles as f32 * splits as f32 / sms as f32;
        waves / waves.ceil()
    };
    let candidates = 1..=MAX_AUTO_SPLITS.min(sms).min(n_tiles);
    let best = candidates.clone().map(efficiency).fold(0.0, f32::max);
    candidates
        .into_iter()
        .find(|&splits| efficiency(splits) >= 0.85 * best)
        .unwrap_or(1)
}

pub(crate) fn prepare(
    stream: &CudaStream,
    problem: &ForwardProblem,
    sequences: &[Sequence],
    options: ScheduleOptions,
    varlen: bool,
    append_kv: bool,
) -> Result<SchedulerMetadata> {
    let physical_sms = stream.context().multiprocessor_count()?;
    let sms = physical_sms
        .checked_sub(options.sm_margin)
        .filter(|count| *count != 0)
        .context("sm_margin must leave at least one SM")?;
    let requested = options.num_splits.unwrap_or(0);
    ensure!(requested <= MAX_SPLITS, "num_splits exceeds 256");
    ensure!(
        sequences.len() == problem.batch_size as usize,
        "incorrect sequence count"
    );
    let empty_kv = problem.global_empty_kv != 0;
    let public_splits = if empty_kv {
        1
    } else if requested != 0 {
        requested
    } else {
        automatic_splits(problem, sms, varlen, append_kv)
    };
    let group = if problem.pack_gqa == 0 {
        1
    } else {
        problem.num_heads / problem.num_kv_heads
    };
    let heads = problem.num_heads / group;
    let mut geometry = forward_geometry(
        problem,
        group,
        varlen && public_splits > 1,
        append_kv,
        stream.context().compute_capability()? == (8, 9),
    );
    let local = local_mask(problem);
    // Q1 decode has few independent head groups. Keep the available split
    // budget for long sequences and divide their K blocks evenly.
    let parallel_decode = geometry.flags & DECODE_WIDE_KV != 0
        && varlen
        && !empty_kv
        && !append_kv
        && !local
        && problem.max_seqlen_q == 1
        && problem.max_seqlen_k >= 4096
        && u64::from(heads) * u64::from(problem.batch_size) <= u64::from(sms)
        && sequences.len() <= VARLEN_BATCHES_PER_PREPARE_CTA;
    // An explicitly unsplit API still exposes no partials. For these
    // low-occupancy plans, use private K partitions to compute its O/LSE.
    let splits = if parallel_decode && requested == 1 {
        // Keep enough K work per CTA to amortize staging and reduction.
        // A 512-token target outperformed the uncapped auto budget on SM89.
        automatic_splits(problem, sms, varlen, append_kv).min(problem.max_seqlen_k.div_ceil(512))
    } else {
        public_splits
    };
    let balance_splits = parallel_decode && splits > 1;
    if balance_splits {
        geometry.flags |= DECODE_BALANCED_SPLITS;
    }
    // Stage-aligned splits keep aligned pages intact and balance explicit
    // dense requests. Left padding still uses the cross-page copy path.
    let logical_n = if balance_splits
        && (problem.page_size != 0 || requested != 0)
        && problem.page_size.is_multiple_of(DECODE_KEY_STAGE)
    {
        DECODE_KEY_STAGE
    } else {
        logical_key_tile(problem, varlen && splits > 1, append_kv)
    };
    let query_blocks =
        |q: u32, tile: u32| (u64::from(q) * u64::from(group)).div_ceil(u64::from(tile));
    let total_blocks = sequences
        .iter()
        .map(|s| query_blocks(s.q_len, LOGICAL_QUERY_TILE) * u64::from(s.k_len.div_ceil(logical_n)))
        .fold(0, u64::saturating_add);
    let target_blocks_per_sm =
        ((total_blocks as f32 * 1.1 * heads as f32 / sms as f32).ceil() as u64).max(1);
    let swizzle_heads = problem.causal != 0 || local;
    // Small-Q balanced splits have short, similarly sized tasks. Give each
    // task a CTA so the hardware scheduler can keep multiple CTAs resident.
    let indexed_decode = balance_splits && !empty_kv;
    let persistent = !indexed_decode
        && !empty_kv
        && ((!varlen && problem.causal != 0) || (varlen && splits > 1));
    let (mut order, mut split_counts): (Vec<_>, Vec<_>) = sequences
        .iter()
        .enumerate()
        .map(|(batch, seq)| {
            let key_blocks = seq.k_len.div_ceil(logical_n);
            let split_count = if balance_splits {
                key_blocks.clamp(1, splits)
            } else if varlen {
                if sequences.len() > VARLEN_BATCHES_PER_PREPARE_CTA {
                    1
                } else {
                    (u64::from(key_blocks).div_ceil(target_blocks_per_sm) as u32).clamp(1, splits)
                }
            } else {
                splits
            };
            let key_blocks_per_split = key_blocks.div_ceil(split_count);
            let head_chunk = if swizzle_heads {
                let kv_bytes_per_head = u64::from(key_blocks_per_split.max(1))
                    * u64::from(logical_n)
                    * u64::from(problem.head_dim)
                    * 4;
                let fit = [16, 8, 4, 2, 1]
                    .into_iter()
                    .find(|&n| u64::from(n) * kv_bytes_per_head <= L2_SWIZZLE_BUDGET)
                    .unwrap_or(1u32);
                (if problem.pack_gqa != 0 {
                    fit
                } else {
                    fit.saturating_mul(problem.num_heads / problem.num_kv_heads)
                })
                .min(heads)
            } else {
                0
            };
            let mut sort_key = i64::from(key_blocks_per_split) * i64::from(logical_n);
            if problem.causal != 0 {
                sort_key -= (query_blocks(seq.q_len, LOGICAL_QUERY_TILE)
                    * u64::from(LOGICAL_QUERY_TILE)) as i64;
            }
            let q_tiles = query_blocks(seq.q_len, geometry.query_tile) as u32;
            (
                (
                    ScheduleBatch {
                        end: 0,
                        batch: batch as u32,
                        q_tiles,
                        splits: split_count,
                        head_chunk,
                    },
                    sort_key,
                ),
                split_count,
            )
        })
        .unzip();
    if varlen && !local {
        for chunk in order.chunks_mut(VARLEN_BATCHES_PER_PREPARE_CTA) {
            chunk.sort_by_key(|(item, key)| (std::cmp::Reverse(*key), item.batch));
        }
    }
    let mut task_count = 0u32;
    let mut batch_order = Vec::new();
    if persistent || indexed_decode {
        batch_order.reserve_exact(order.len());
        for (mut item, _) in order {
            let tasks = item
                .q_tiles
                .checked_mul(item.splits)
                .and_then(|count| count.checked_mul(heads))
                .context("persistent scheduler batch task count exceeds u32")?;
            task_count = task_count
                .checked_add(tasks)
                .context("persistent scheduler task count exceeds u32")?;
            item.end = task_count;
            batch_order.push(item);
        }
        ensure!(
            !persistent || task_count <= u32::MAX - sms,
            "persistent scheduler semaphore would overflow"
        );
    }
    let grid = if persistent {
        (sms.min(task_count).max(1), 1, 1)
    } else if indexed_decode {
        (task_count.max(1), 1, 1)
    } else {
        let grid_x = query_blocks(problem.max_seqlen_q, geometry.query_tile) * u64::from(splits);
        ensure!(
            grid_x <= i32::MAX as u64,
            "scheduled query grid exceeds CUDA limits"
        );
        (grid_x as u32, heads, problem.batch_size)
    };
    let lse_elements = if problem.packed_q != 0 {
        problem.total_q as usize
    } else {
        (problem.max_seqlen_q as usize)
            .checked_mul(problem.batch_size as usize)
            .context("dense LSE sequence size overflows usize")?
    }
    .checked_mul(problem.num_heads as usize)
    .context("LSE size overflows usize")?;
    let partial_rows = if splits == 1 {
        0
    } else {
        lse_elements
            .checked_mul(splits as usize)
            .context("split LSE size overflows usize")?
    };
    let partial_values = partial_rows
        .checked_mul(problem.head_dim as usize)
        .context("split output size overflows usize")?;
    let combine_rows_per_batch = if splits == 1 {
        0
    } else {
        let rows = u64::from(problem.max_seqlen_q) * u64::from(problem.num_heads);
        ensure!(
            rows <= i32::MAX as u64,
            "combine query grid exceeds CUDA limits"
        );
        rows as u32
    };

    let batch_order = DeviceBuffer::from_host(stream, &batch_order)?;
    let device_split_counts = DeviceBuffer::from_host(stream, &split_counts)?;
    if public_splits == 1 && splits > 1 {
        split_counts.fill(1);
    }
    let semaphore = DeviceBuffer::zeroed(stream, usize::from(persistent))?;
    let partial_output = DeviceBuffer::zeroed(stream, partial_values)?;
    let partial_lse = DeviceBuffer::zeroed(stream, partial_rows)?;
    let descriptor = DeviceBuffer::from_host(
        stream,
        &[ForwardSchedule {
            batch_order: batch_order.cu_deviceptr(),
            split_counts: device_split_counts.cu_deviceptr(),
            semaphore: semaphore.cu_deviceptr(),
            partial_output: partial_output.cu_deviceptr(),
            partial_lse: partial_lse.cu_deviceptr(),
            lse_elements: lse_elements as u64,
            task_count,
            splits,
            key_tile: logical_n,
            head_groups: heads,
            stages: geometry.stages,
            geometry_flags: geometry.flags,
        }],
    )?;
    Ok(SchedulerMetadata {
        workspace: Arc::new(Workspace {
            descriptor,
            _batch_order: batch_order,
            _device_split_counts: device_split_counts,
            semaphore,
            partial_output,
            partial_lse,
        }),
        submission: Mutex::new(()),
        grid,
        split_counts,
        splits: public_splits,
        combine_rows_per_batch,
        persistent,
        geometry,
    })
}

pub struct AttentionCombine {
    module: kernels::LoadedModule,
}

impl AttentionCombine {
    pub fn load(context: &Arc<CudaContext>) -> Result<Self> {
        // SAFETY: This build's CUDA Oxide bundle uses the public combine ABI.
        Ok(Self {
            module: unsafe { kernels::load(context)? },
        })
    }

    /// Enqueue combine after forward on the same stream. The lowp caller
    /// retains problem, sequences, output and LSE leases until both launches
    /// complete. The ScheduledLaunch retains its own workspace and leases.
    pub(crate) fn finish_forward(
        &self,
        stream: &CudaStream,
        problem: &DeviceBuffer<ForwardProblem>,
        sequences: &DeviceBuffer<Sequence>,
        launch: &ScheduledLaunch<'_>,
        output: &DeviceBuffer<u16>,
        lse: &DeviceBuffer<f32>,
    ) -> Result<()> {
        if launch.workspace.partial_lse.is_empty() {
            return Ok(());
        }
        let prepared = self.module.prepare_combine_forward(LaunchConfig3D::new(
            (launch.combine_rows_per_batch, 1, sequences.len() as u32),
            (128, 1, 1),
            0,
        ))?;
        // SAFETY: Forward wrote each active row/split that combine reads.
        // Buffer validity and aliasing checks are owned by the forward API.
        let submitted = unsafe {
            self.module.combine_forward(
                stream,
                &prepared,
                problem.cu_deviceptr() as *const ForwardProblem,
                sequences.cu_deviceptr() as *const Sequence,
                launch.device_ptr(),
                output.cu_deviceptr() as *mut u16,
                lse.cu_deviceptr() as *mut f32,
            )
        };
        let retained = completion::retain_until_complete(self.module.clone(), stream);
        submitted?;
        retained?;
        Ok(())
    }
}

/// The standalone reference combine API uses shape [split, B, S, H, D]
/// for partial output and [split, B, S, H] for partial LSE. The D stride
/// is implicitly one, and the partial LSE S stride must also be one.
#[derive(Clone, Copy, Debug)]
pub struct CombineConfig {
    pub num_splits: usize,
    pub batch_size: usize,
    pub query_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub partial_output_strides: [usize; 4],
    pub partial_lse_strides: [usize; 4],
    pub output_strides: [usize; 3],
}

pub enum CombineOutput<'a> {
    F32(&'a mut DeviceBuffer<f32>),
    Lowp {
        buffer: &'a mut DeviceBuffer<u16>,
        dtype: LowpDType,
    },
}

fn span<const N: usize>(
    shape: [usize; N],
    strides: [usize; N],
    element_span: usize,
    writable: bool,
) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut axes: [(usize, usize); N] = std::array::from_fn(|i| (shape[i], strides[i]));
    axes.sort_unstable_by_key(|&(_, stride)| stride);
    let mut result = element_span;
    for (length, stride) in axes {
        if length > 1 {
            ensure!(!writable || stride >= result, "combine output rows overlap");
            result = (length - 1)
                .checked_mul(stride)
                .and_then(|offset| offset.checked_add(result))
                .context("strided combine tensor span exceeds usize")?;
        }
    }
    Ok(result)
}

impl AttentionCombine {
    /// Combine independently produced FP32 partials with their LSEs.
    /// Output uses the caller's B/S/H strides. LSE is contiguous BHS,
    /// which can be viewed as BSH with strides [H*S, 1, S].
    pub fn combine(
        &self,
        stream: &CudaStream,
        partial_output: &DeviceBuffer<f32>,
        partial_lse: &DeviceBuffer<f32>,
        output: CombineOutput<'_>,
        lse: &mut DeviceBuffer<f32>,
        config: CombineConfig,
    ) -> Result<()> {
        let CombineConfig {
            num_splits,
            batch_size,
            query_len,
            num_heads,
            head_dim,
            partial_output_strides,
            partial_lse_strides,
            output_strides,
        } = config;
        ensure!(
            (1..=MAX_SPLITS as usize).contains(&num_splits),
            "num_splits must be in 1..=256"
        );
        ensure!(
            num_heads > 0 && head_dim > 0,
            "combine head count and dimension must be positive"
        );
        ensure!(
            partial_lse_strides[2] == 1,
            "partial LSE sequence stride must be one"
        );
        let o_and_lse_shape = [num_splits, batch_size, query_len, num_heads];
        let lse_rows = batch_size
            .checked_mul(query_len)
            .and_then(|size| size.checked_mul(num_heads))
            .context("combine LSE size exceeds usize")?;
        ensure!(
            lse_rows <= i32::MAX as usize,
            "combine grid exceeds CUDA limits"
        );

        let (o16, o32, dtype, out_len, out_storage) = match output {
            CombineOutput::F32(buffer) => (
                core::ptr::null_mut(),
                buffer.cu_deviceptr() as *mut f32,
                2,
                buffer.len(),
                buffer.storage(),
            ),
            CombineOutput::Lowp { buffer, dtype } => (
                buffer.cu_deviceptr() as *mut u16,
                core::ptr::null_mut(),
                dtype as u32,
                buffer.len(),
                buffer.storage(),
            ),
        };
        let partial_storage = partial_output.storage();
        let partial_lse_storage = partial_lse.storage();
        let lse_storage = lse.storage();
        ensure!(
            partial_output.len() >= span(o_and_lse_shape, partial_output_strides, head_dim, false)?
                && partial_lse.len() >= span(o_and_lse_shape, partial_lse_strides, 1, false)?
                && out_len
                    >= span(
                        [batch_size, query_len, num_heads],
                        output_strides,
                        head_dim,
                        true
                    )?
                && lse.len() >= lse_rows,
            "combine buffers are smaller than their strided spans"
        );
        let context = stream.context().as_ref();
        ensure!(
            [
                partial_storage,
                partial_lse_storage,
                out_storage,
                lse_storage
            ]
            .iter()
            .all(|storage| storage.context().as_ref() == context)
                && self.module.as_cuda_module().context().as_ref() == context,
            "combine module, tensors and stream must share a CUDA context"
        );
        if lse_rows == 0 {
            return Ok(());
        }
        let o_id = out_storage.allocation_id();
        let lse_id = lse_storage.allocation_id();
        ensure!(
            o_id != lse_id
                && [partial_storage, partial_lse_storage]
                    .iter()
                    .all(|storage| {
                        let id = storage.allocation_id();
                        id != o_id && id != lse_id
                    }),
            "combine output and LSE must be disjoint from all inputs and each other"
        );

        let desc = DeviceBuffer::from_host(
            stream,
            &[CombineProblem {
                partial_o_strides: partial_output_strides.map(|s| s as u64),
                partial_lse_strides: partial_lse_strides.map(|s| s as u64),
                output_strides: output_strides.map(|s| s as u64),
                q_len: query_len as u32,
                heads: num_heads as u32,
                dim: u32::try_from(head_dim).context("combine head dimension exceeds u32")?,
                splits: num_splits as u32,
                dtype,
            }],
        )?;
        let prepared = self.module.prepare_combine_dense(LaunchConfig3D::new(
            (lse_rows as u32, 1, 1),
            (128, 1, 1),
            0,
        ))?;
        let leases = [
            partial_storage.acquire(stream, false, false)?,
            partial_lse_storage.acquire(stream, false, false)?,
            out_storage.acquire(stream, true, false)?,
            lse_storage.acquire(stream, true, false)?,
            desc.storage().acquire(stream, false, false)?,
        ];
        // SAFETY: Span, context and disjointness checks cover all accesses.
        let submitted = unsafe {
            self.module.combine_dense(
                stream,
                &prepared,
                partial_output.cu_deviceptr() as *const f32,
                partial_lse.cu_deviceptr() as *const f32,
                o16,
                o32,
                lse.cu_deviceptr() as *mut f32,
                desc.cu_deviceptr() as *const CombineProblem,
            )
        };
        let mut retained = completion::retain_until_complete(self.module.clone(), stream);
        for lease in leases {
            retained = retained.and(lease.retain_until_complete(stream));
        }
        submitted?;
        retained?;
        Ok(())
    }
}
