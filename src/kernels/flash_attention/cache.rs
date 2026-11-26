//! SM8x decode attention over dense or paged, optionally updated KV caches.

use std::{collections::HashSet, sync::Arc};

use anyhow::{Context, Result, ensure};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig3D, completion};

use super::cache_kernel::{CacheSequence, CacheTransform, kernels};
use super::lowp::{LowpConfig, LowpFlashAttention, LowpPlan, StridedLayouts, tensor_span};
use super::metadata::Sequence;
use super::schedule::ScheduleOptions;

/// Page table with contiguous columns and an optional row gap.
#[derive(Clone, Copy, Debug)]
pub struct PageTable<'a> {
    pub entries: &'a [i32],
    pub row_stride: usize,
    pub page_count: usize,
    pub page_size: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CacheMetadata<'a> {
    /// Number of cache batches, or page table rows for paged storage.
    pub cache_batches: usize,
    pub page_table: Option<PageTable<'a>>,
    pub kv_batch_idx: Option<&'a [i32]>,
    pub cu_seqlens_q: Option<&'a [i32]>,
    pub seqused_q: Option<&'a [i32]>,
    /// Current physical cache lengths, including left padding, before append.
    /// Entries are indexed by query batch, including when remapping KV.
    pub seqused_k: Option<&'a [i32]>,
    pub leftpad_k: Option<&'a [i32]>,
}

#[derive(Clone, Copy, Debug)]
pub struct RotaryConfig<'a> {
    pub dim: usize,
    pub table_len: usize,
    pub interleaved: bool,
    /// Optional starting RoPE index per query batch. Defaults to seqused_k.
    pub positions: Option<&'a [i32]>,
}

#[derive(Clone, Copy, Debug)]
pub struct CacheAppendConfig<'a> {
    /// Length of each dense append. Ignored for packed THD appends.
    pub new_key_len: usize,
    pub cu_seqlens_k_new: Option<&'a [i32]>,
    pub key_strides: [usize; 3],
    pub value_strides: [usize; 3],
    pub rotary: Option<RotaryConfig<'a>>,
}

pub struct CacheAppend<'a> {
    pub key: &'a DeviceBuffer<u16>,
    pub value: &'a DeviceBuffer<u16>,
    /// Contiguous [table_len, rotary_dim / 2] buffers in the attention dtype.
    pub rotary: Option<(&'a DeviceBuffer<u16>, &'a DeviceBuffer<u16>)>,
}

#[derive(Debug)]
pub struct LowpFlashAttentionCache {
    module: kernels::LoadedModule,
}

pub struct CachePlan {
    forward: LowpPlan,
    append: Option<AppendPlan>,
    query_span: usize,
}

impl CachePlan {
    pub fn lse_elements(&self) -> usize {
        self.forward.lse_elements()
    }

    /// Global split count selected for this cache plan.
    pub fn num_splits(&self) -> u32 {
        self.forward.scheduler_metadata().num_splits()
    }

    /// Effective split counts in the original query batch order.
    pub fn splits_per_sequence(&self) -> &[u32] {
        self.forward.scheduler_metadata().splits_per_sequence()
    }

    /// Whether executing this plan writes KV cache rows.
    pub fn updates_cache(&self) -> bool {
        self.append
            .as_ref()
            .is_some_and(|append| append.updates_cache)
    }
}

struct AppendPlan {
    transform: DeviceBuffer<CacheTransform>,
    sequences: DeviceBuffer<CacheSequence>,
    grid: (u32, u32, u32),
    spans: [usize; 2],
    rotary: Option<usize>,
    updates_cache: bool,
}

impl LowpFlashAttentionCache {
    pub fn load(context: &Arc<CudaContext>) -> Result<Self> {
        // SAFETY: The bundle contains the transform kernel with this crate's ABI.
        Ok(Self {
            module: unsafe { kernels::load(context)? },
        })
    }

    /// Prepare cache forward with physical cache capacity in config.max_key_len.
    /// The plan can be reused at the same lengths. Prepare a new plan to advance
    /// the lengths between decode steps.
    pub fn prepare(
        &self,
        attention: &LowpFlashAttention,
        stream: &CudaStream,
        config: LowpConfig,
        layouts: StridedLayouts,
        metadata: CacheMetadata<'_>,
        append: Option<CacheAppendConfig<'_>>,
    ) -> Result<CachePlan> {
        self.prepare_with_schedule(
            attention,
            stream,
            config,
            layouts,
            metadata,
            append,
            ScheduleOptions::default(),
        )
    }

    pub fn prepare_with_schedule(
        &self,
        attention: &LowpFlashAttention,
        stream: &CudaStream,
        config: LowpConfig,
        mut layouts: StridedLayouts,
        metadata: CacheMetadata<'_>,
        append: Option<CacheAppendConfig<'_>>,
        schedule: ScheduleOptions,
    ) -> Result<CachePlan> {
        ensure!(
            self.module.as_cuda_module().context().as_ref() == stream.context().as_ref(),
            "cache transform and stream must share a CUDA context"
        );
        let batch = config.batch_size;
        let capacity = config.max_key_len;
        ensure!(
            batch <= u16::MAX as usize
                && capacity <= i32::MAX as usize
                && config.max_query_len <= i32::MAX as usize,
            "cache dimensions exceed the launch limits"
        );
        for values in [
            metadata.kv_batch_idx,
            metadata.seqused_q,
            metadata.seqused_k,
            metadata.leftpad_k,
            append
                .and_then(|append| append.rotary)
                .and_then(|rotary| rotary.positions),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                values.len() == batch && values.iter().all(|&value| value >= 0),
                "cache metadata must contain one non-negative value per query batch"
            );
        }
        ensure!(
            metadata.kv_batch_idx.is_some() || metadata.cache_batches == batch,
            "cache batch must match query batch without remapping"
        );
        if let Some(append) = append {
            ensure!(
                metadata.seqused_k.is_some(),
                "appending requires the current cache lengths"
            );
            ensure!(
                config.max_query_len <= capacity,
                "max_query_len exceeds the cache capacity"
            );
            ensure!(
                append.cu_seqlens_k_new.is_some() || append.new_key_len <= capacity,
                "append length exceeds the cache capacity"
            );
        }

        let (k_batches, k_rows, pages) = if let Some(table) = metadata.page_table {
            ensure!(
                table.page_size != 0
                    && table.page_size <= i32::MAX as usize
                    && capacity % table.page_size == 0,
                "cache capacity must be a multiple of a positive page size"
            );
            let columns = capacity / table.page_size;
            let span = if metadata.cache_batches == 0 || columns == 0 {
                0
            } else {
                (metadata.cache_batches - 1)
                    .checked_mul(table.row_stride)
                    .and_then(|offset| offset.checked_add(columns))
                    .context("page table span overflows usize")?
            };
            ensure!(
                table.entries.len() >= span,
                "page table storage is too small"
            );
            (
                table.page_count,
                table.page_size,
                Some((
                    table.entries,
                    table.page_size as u32,
                    table.row_stride as u64,
                )),
            )
        } else {
            (metadata.cache_batches, capacity, None)
        };
        let k_shape = [k_batches, k_rows, config.num_kv_heads, config.head_dim];
        let packed_q = metadata.cu_seqlens_q.is_some();
        let q_total = offsets_extent(metadata.cu_seqlens_q, batch, config.max_query_len)?;
        let q_shape = [
            if packed_q { 1 } else { batch },
            q_total,
            config.num_heads,
            config.head_dim,
        ];
        let query_span = tensor_span(q_shape, layouts.query, false)?;
        let source_q = layouts.query;

        let rotary = append.and_then(|append| append.rotary);
        let rotary_span = if let Some(rotary) = rotary {
            ensure!(
                rotary.dim != 0 && rotary.dim <= config.head_dim && rotary.dim % 16 == 0,
                "rotary dimension must be a positive multiple of 16 within head_dim"
            );
            ensure!(
                rotary.table_len <= i32::MAX as usize
                    && (pages.is_none() || rotary.table_len >= capacity),
                "invalid rotary table length for KV cache"
            );
            layouts.query = contiguous_strides(q_shape)?;
            Some(
                rotary
                    .table_len
                    .checked_mul(rotary.dim / 2)
                    .context("rotary table is too large")?,
            )
        } else {
            None
        };
        let new_offsets = append.and_then(|append| append.cu_seqlens_k_new);
        let new_dense = append.map_or(0, |append| append.new_key_len);
        let new_total = offsets_extent(new_offsets, batch, capacity)?;
        let new_shape = [
            if new_offsets.is_some() { 1 } else { batch },
            if new_offsets.is_some() {
                new_total
            } else {
                new_dense
            },
            config.num_kv_heads,
            config.head_dim,
        ];

        let mut sequences = Vec::with_capacity(batch);
        let mut cache_sequences = Vec::with_capacity(batch);
        let mut written_tokens = HashSet::new();
        let mut max_append = 0;
        let mut max_used_q = 0;
        let mut max_advanced_q_position = None;
        for b in 0..batch {
            let (q_start, q_extent) =
                sequence_segment(metadata.cu_seqlens_q, b, config.max_query_len);
            let q_len = entry(metadata.seqused_q, b, q_extent);
            let old_used = entry(metadata.seqused_k, b, capacity);
            let leftpad = entry(metadata.leftpad_k, b, 0);
            let kv_batch = entry(metadata.kv_batch_idx, b, b);
            let (new_start, new_len) = sequence_segment(new_offsets, b, new_dense);
            let final_used = old_used
                .checked_add(new_len)
                .context("appended key length overflows")?;
            // The SM8x scheduler emits no work for batches without query rows.
            let write_len = if q_len == 0 { 0 } else { new_len };
            let write_end = old_used + write_len;
            ensure!(
                q_len <= q_extent
                    && leftpad <= old_used
                    && final_used <= capacity
                    && kv_batch < metadata.cache_batches,
                "invalid sequence length, cache append, or KV batch mapping for batch {b}"
            );
            if let Some(table) = metadata.page_table {
                // Only pages intersecting the effective interval are read.
                if q_len != 0 && leftpad < final_used {
                    for slot in leftpad / table.page_size..=(final_used - 1) / table.page_size {
                        let page = table.entries[kv_batch * table.row_stride + slot];
                        ensure!(
                            page >= 0 && (page as usize) < table.page_count,
                            "invalid active KV page for query batch {b}"
                        );
                    }
                }
                for position in old_used..write_end {
                    let page =
                        table.entries[kv_batch * table.row_stride + position / table.page_size];
                    ensure!(
                        written_tokens.insert((page as usize, position % table.page_size)),
                        "two cache appends target the same physical token"
                    );
                }
            } else {
                for position in old_used..write_end {
                    ensure!(
                        written_tokens.insert((kv_batch, position)),
                        "two cache appends target the same physical token"
                    );
                }
            }
            let rotary_start = entry(rotary.and_then(|r| r.positions), b, old_used);
            let rotated_q_len = if final_used == leftpad { 0 } else { q_len };
            if let Some(rotary) = rotary {
                ensure!(
                    (rotated_q_len == 0 || rotary_start < rotary.table_len)
                        && (write_len == 0 || rotary_start + write_len <= rotary.table_len),
                    "rotary table is too short for query or new key positions"
                );
                if rotated_q_len > 0 {
                    let required = rotary_start + rotated_q_len;
                    max_advanced_q_position =
                        Some(max_advanced_q_position.unwrap_or(0).max(required));
                }
            }
            max_append = max_append.max(write_len);
            max_used_q = max_used_q.max(rotated_q_len);
            sequences.push(Sequence {
                q_start: q_start as u32,
                k_start: leftpad as u32,
                q_len: q_len as u32,
                k_len: (final_used - leftpad) as u32,
                q_extent: q_extent as u32,
                kv_batch: u32::try_from(kv_batch).context("cache batch index exceeds u32")?,
            });
            cache_sequences.push(CacheSequence {
                old_key_len: (old_used - leftpad) as u32,
                new_start: new_start as u32,
                new_len: write_len as u32,
                rotary_start: rotary_start as u32,
            });
        }
        if max_append > 0 {
            tensor_span(k_shape, layouts.key, true)?;
            tensor_span(k_shape, layouts.value, true)?;
        }
        if append.is_some() {
            ensure!(
                config
                    .num_heads
                    .checked_mul(config.head_dim)
                    .is_some_and(|width| width <= (u32::MAX - 128) as usize),
                "cache query head width exceeds the transform index range"
            );
        }

        // SAFETY: The sequence offsets, remapping, page table and written
        // ranges were checked against the physical tensor and page shapes.
        let forward = unsafe {
            attention.prepare_resolved_with_schedule(
                stream,
                config,
                layouts,
                &sequences,
                q_shape,
                k_shape,
                packed_q,
                pages,
                schedule,
                true,
                append.is_some(),
                None,
            )?
        };
        let advance = forward.descriptor.causal != 0
            || forward.descriptor.window_left >= 0
            || forward.descriptor.window_right >= 0
            || forward.descriptor.attention_chunk > 0;
        if let Some(rotary) = rotary {
            ensure!(
                !advance || max_advanced_q_position.unwrap_or(0) <= rotary.table_len,
                "rotary table is too short for advancing query positions"
            );
        }
        let append = append
            .map(|append| -> Result<_> {
                let transform = CacheTransform {
                    query_strides: source_q.map(|stride| stride as u64),
                    new_key_strides: append.key_strides.map(|stride| stride as u64),
                    new_value_strides: append.value_strides.map(|stride| stride as u64),
                    packed_new: u32::from(new_offsets.is_some()),
                    rotary_dim: rotary.map_or(0, |rotary| rotary.dim as u32),
                    interleaved: u32::from(rotary.is_some_and(|rotary| rotary.interleaved)),
                };
                let rows = if rotary.is_some() {
                    max_append.max(max_used_q)
                } else {
                    max_append
                };
                Ok(AppendPlan {
                    transform: DeviceBuffer::from_host(stream, &[transform])?,
                    sequences: DeviceBuffer::from_host(stream, &cache_sequences)?,
                    grid: (rows as u32, batch as u32, 1),
                    spans: [
                        tensor_span(new_shape, append.key_strides, false)?,
                        tensor_span(new_shape, append.value_strides, false)?,
                    ],
                    rotary: rotary_span,
                    updates_cache: max_append > 0,
                })
            })
            .transpose()?;
        Ok(CachePlan {
            forward,
            append,
            query_span,
        })
    }

    /// Optionally update K/V in place, then enqueue attention on the same stream.
    pub fn forward(
        &self,
        attention: &LowpFlashAttention,
        stream: &CudaStream,
        plan: &CachePlan,
        query: &DeviceBuffer<u16>,
        key: &mut DeviceBuffer<u16>,
        value: &mut DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        lse: &mut DeviceBuffer<f32>,
        append: Option<CacheAppend<'_>>,
    ) -> Result<()> {
        let context = stream.context().as_ref();
        ensure!(
            query.context().as_ref() == context
                && self.module.as_cuda_module().context().as_ref() == context,
            "cache query, transform and stream must share a CUDA context"
        );
        ensure!(
            query.len() >= plan.query_span,
            "cache query buffer is too small"
        );
        ensure!(
            append.is_some() == plan.append.is_some(),
            "cache append inputs must match the prepared plan"
        );
        let Some((append_plan, append)) = plan.append.as_ref().zip(append) else {
            return attention.forward(stream, &plan.forward, query, key, value, output, lse);
        };
        ensure!(
            append.key.len() >= append_plan.spans[0] && append.value.len() >= append_plan.spans[1],
            "append input buffers are too small"
        );
        ensure!(
            append.rotary.is_some() == append_plan.rotary.is_some(),
            "rotary input buffers must match the prepared plan"
        );
        if let Some(((cos, sin), size)) = append.rotary.zip(append_plan.rotary) {
            ensure!(
                cos.len() >= size && sin.len() >= size,
                "rotary input buffers are too small"
            );
        }
        let reads = [
            Some(query),
            Some(append.key),
            Some(append.value),
            append.rotary.map(|(cos, _)| cos),
            append.rotary.map(|(_, sin)| sin),
        ];
        ensure!(
            reads
                .iter()
                .flatten()
                .all(|buffer| buffer.context().as_ref() == context),
            "append input buffers must be on the same CUDA context as the cache"
        );

        let mut scratch = append_plan
            .rotary
            .map(|_| DeviceBuffer::<u16>::zeroed(stream, plan.forward.spans[0]))
            .transpose()?;
        attention.validate_forward(
            stream,
            &plan.forward,
            scratch.as_ref().unwrap_or(query),
            key,
            value,
            output,
            lse,
        )?;
        let output_id = output.storage().allocation_id();
        let lse_id = lse.storage().allocation_id();
        ensure!(
            reads.iter().flatten().all(|buffer| {
                let id = buffer.storage().allocation_id();
                id != output_id && id != lse_id
            }),
            "cache output and LSE must be disjoint from transform inputs"
        );
        if append_plan.grid.0 != 0 && append_plan.grid.1 != 0 {
            let key_id = key.storage().allocation_id();
            let value_id = value.storage().allocation_id();
            ensure!(
                !append_plan.updates_cache
                    || (key_id != value_id
                        && reads.iter().flatten().all(|buffer| {
                            let id = buffer.storage().allocation_id();
                            id != key_id && id != value_id
                        })),
                "cache destinations must be disjoint from each other and the transform inputs"
            );
            let launch = self.module.prepare_transform_cache(LaunchConfig3D::new(
                append_plan.grid,
                (128, 1, 1),
                0,
            ))?;
            let mut leases = Vec::with_capacity(13);
            for buffer in reads.into_iter().flatten() {
                leases.push(buffer.storage().acquire(stream, false, false)?);
            }
            if append_plan.updates_cache {
                leases.push(key.storage().acquire(stream, true, false)?);
                leases.push(value.storage().acquire(stream, true, false)?);
            }
            if let Some(scratch) = scratch.as_mut() {
                leases.push(scratch.storage().acquire(stream, true, false)?);
            }
            if let Some(table) = &plan.forward.page_table {
                leases.push(table.storage().acquire(stream, false, false)?);
            }
            leases.push(
                plan.forward
                    .problem
                    .storage()
                    .acquire(stream, false, false)?,
            );
            leases.push(
                plan.forward
                    .sequences
                    .storage()
                    .acquire(stream, false, false)?,
            );
            leases.push(
                append_plan
                    .transform
                    .storage()
                    .acquire(stream, false, false)?,
            );
            leases.push(
                append_plan
                    .sequences
                    .storage()
                    .acquire(stream, false, false)?,
            );
            let (cos, sin) =
                append
                    .rotary
                    .map_or((std::ptr::null(), std::ptr::null()), |(cos, sin)| {
                        (
                            cos.cu_deviceptr() as *const u16,
                            sin.cu_deviceptr() as *const u16,
                        )
                    });
            // SAFETY: The descriptors, all spans and non-aliasing write ranges
            // were validated above. Every referenced allocation has a lease.
            let submitted = unsafe {
                self.module.transform_cache(
                    stream,
                    &launch,
                    query.cu_deviceptr() as *const u16,
                    append.key.cu_deviceptr() as *const u16,
                    append.value.cu_deviceptr() as *const u16,
                    key.cu_deviceptr() as *mut u16,
                    value.cu_deviceptr() as *mut u16,
                    scratch
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |q| q.cu_deviceptr() as *mut u16),
                    cos,
                    sin,
                    plan.forward.problem.cu_deviceptr() as *const _,
                    plan.forward.sequences.cu_deviceptr() as *const _,
                    append_plan.sequences.cu_deviceptr() as *const _,
                    append_plan.transform.cu_deviceptr() as *const _,
                )
            };
            let mut retained = completion::retain_until_complete(self.module.clone(), stream);
            for lease in leases {
                retained = retained.and(lease.retain_until_complete(stream));
            }
            submitted?;
            retained?;
        }

        attention.forward(
            stream,
            &plan.forward,
            scratch.as_ref().unwrap_or(query),
            key,
            value,
            output,
            lse,
        )
    }
}

fn entry(values: Option<&[i32]>, batch: usize, default: usize) -> usize {
    values.map_or(default, |values| values[batch] as usize)
}

fn offsets_extent(offsets: Option<&[i32]>, batch: usize, max_len: usize) -> Result<usize> {
    let Some(offsets) = offsets else {
        return Ok(max_len);
    };
    ensure!(
        offsets.len() == batch + 1
            && offsets[0] == 0
            && offsets.windows(2).all(|pair| {
                pair[1]
                    .checked_sub(pair[0])
                    .is_some_and(|len| len >= 0 && len as usize <= max_len)
            }),
        "invalid or oversized cumulative cache sequence offsets"
    );
    Ok(offsets[batch] as usize)
}

fn sequence_segment(offsets: Option<&[i32]>, batch: usize, dense_len: usize) -> (usize, usize) {
    offsets.map_or((0, dense_len), |offsets| {
        let start = offsets[batch] as usize;
        let end = offsets[batch + 1] as usize;
        (start, end - start)
    })
}

fn contiguous_strides([_, tokens, heads, dim]: [usize; 4]) -> Result<[usize; 3]> {
    let row = heads
        .checked_mul(dim)
        .context("query stride overflows usize")?;
    let batch = row
        .checked_mul(tokens)
        .context("query batch stride overflows usize")?;
    Ok([batch, row, dim])
}
