//! SM8x FP16/BF16 attention with FP32 accumulation and log-sum-exp.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cuda_core::{
    CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D, LaunchConfig3D, completion,
};

use super::lowp_kernel::kernels;
use super::metadata::{ForwardProblem, Sequence, SequenceInput, kernels as metadata_kernels};
use super::schedule::{self, AttentionCombine, ScheduleOptions, SchedulerMetadata};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowpDType {
    F16 = 0,
    BF16 = 1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowpConfig {
    pub batch_size: usize,
    pub max_query_len: usize,
    pub max_key_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dtype: LowpDType,
    pub causal: bool,
    pub scale: Option<f32>,
    pub window_left: Option<usize>,
    pub window_right: Option<usize>,
    pub attention_chunk: usize,
    pub softcap: Option<f32>,
}

/// Element strides for batch, sequence, and head. The channel stride is one.
/// A packed tensor ignores its batch stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StridedLayouts {
    pub query: [usize; 3],
    pub key: [usize; 3],
    pub value: [usize; 3],
    pub output: [usize; 3],
}

/// Optional per-batch metadata. Cumulative offsets select packed THD storage.
/// Used lengths count the physical prefix, including left padding for KV.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SequenceMetadata<'a> {
    pub cu_seqlens_q: Option<&'a [i32]>,
    pub cu_seqlens_k: Option<&'a [i32]>,
    pub seqused_q: Option<&'a [i32]>,
    pub seqused_k: Option<&'a [i32]>,
    pub leftpad_k: Option<&'a [i32]>,
}

pub struct LowpFlashAttention {
    module: kernels::LoadedModule,
    combine: AttentionCombine,
    metadata: metadata_kernels::LoadedModule,
}

/// Validated configuration and device descriptors reusable across launches.
pub struct LowpPlan {
    pub(super) problem: DeviceBuffer<ForwardProblem>,
    pub(super) sequences: DeviceBuffer<Sequence>,
    pub(super) spans: [usize; 4],
    pub(crate) shapes: [[usize; 4]; 2],
    pub(super) training_compatible: bool,
    pub(super) dense_training: bool,
    pub(super) descriptor: ForwardProblem,
    pub(super) page_table: Option<DeviceBuffer<i32>>,
    lse_elements: usize,
    schedule: SchedulerMetadata,
}

impl LowpPlan {
    /// Number of FP32 elements in contiguous BHS or packed HT LSE.
    pub fn lse_elements(&self) -> usize {
        self.lse_elements
    }

    /// Reusable SM8x scheduling metadata for this plan.
    pub fn scheduler_metadata(&self) -> &SchedulerMetadata {
        &self.schedule
    }
}

impl LowpFlashAttention {
    pub fn load(context: &Arc<CudaContext>) -> Result<Self> {
        ensure!(
            context.compute_capability()? >= (8, 0),
            "low-precision attention requires SM80 or newer"
        );
        // SAFETY: This crate's CUDA Oxide bundle defines the launch ABI below.
        Ok(Self {
            module: unsafe { kernels::load(context)? },
            combine: AttentionCombine::load(context)?,
            // SAFETY: Same crate-embedded launch ABI and CUDA context.
            metadata: unsafe { metadata_kernels::load(context)? },
        })
    }

    pub fn prepare(
        &self,
        stream: &CudaStream,
        config: LowpConfig,
        layouts: StridedLayouts,
        metadata: SequenceMetadata<'_>,
    ) -> Result<LowpPlan> {
        self.prepare_with_schedule(
            stream,
            config,
            layouts,
            metadata,
            ScheduleOptions::default(),
        )
    }

    pub fn prepare_with_schedule(
        &self,
        stream: &CudaStream,
        config: LowpConfig,
        layouts: StridedLayouts,
        metadata: SequenceMetadata<'_>,
        schedule: ScheduleOptions,
    ) -> Result<LowpPlan> {
        let LowpConfig {
            batch_size,
            max_query_len,
            max_key_len,
            num_heads,
            num_kv_heads,
            head_dim,
            ..
        } = config;
        ensure!(
            batch_size <= u16::MAX as usize,
            "attention batch exceeds the CUDA grid limit"
        );
        let max_q = i32::try_from(max_query_len).context("max_query_len exceeds int32")? as u32;
        let max_k = i32::try_from(max_key_len).context("max_key_len exceeds int32")? as u32;
        let q_extent = packed_extent(metadata.cu_seqlens_q, batch_size, max_q)?;
        let k_extent = packed_extent(metadata.cu_seqlens_k, batch_size, max_k)?;
        for values in [metadata.seqused_q, metadata.seqused_k, metadata.leftpad_k]
            .into_iter()
            .flatten()
        {
            ensure!(
                values.len() == batch_size,
                "per-sequence metadata must have batch_size entries"
            );
            ensure!(
                values.iter().all(|&value| value >= 0),
                "negative sequence metadata"
            );
        }

        let mut sequences = Vec::with_capacity(batch_size);
        for batch in 0..batch_size {
            let (q_start, q_extent) = sequence_extent(metadata.cu_seqlens_q, batch, max_q);
            let (k_start, k_extent) = sequence_extent(metadata.cu_seqlens_k, batch, max_k);
            let q_len = metadata
                .seqused_q
                .map_or(q_extent, |used| used[batch] as u32);
            let k_used = metadata
                .seqused_k
                .map_or(k_extent, |used| used[batch] as u32);
            let leftpad = metadata.leftpad_k.map_or(0, |pad| pad[batch] as u32);
            ensure!(
                q_len <= q_extent && k_used <= k_extent && leftpad <= k_used,
                "invalid used length or KV left padding for sequence {batch}"
            );
            sequences.push(Sequence {
                q_start,
                k_start: k_start + leftpad,
                q_len,
                k_len: k_used - leftpad,
                q_extent,
                kv_batch: if metadata.cu_seqlens_k.is_some() {
                    0
                } else {
                    batch as u32
                },
            });
        }

        let q_batches = if metadata.cu_seqlens_q.is_some() {
            1
        } else {
            batch_size
        };
        let k_batches = if metadata.cu_seqlens_k.is_some() {
            1
        } else {
            batch_size
        };
        let q_shape = [q_batches, q_extent as usize, num_heads, head_dim];
        let k_shape = [k_batches, k_extent as usize, num_kv_heads, head_dim];
        // SAFETY: The extents, used lengths and padding above restrict all
        // sequence offsets to the declared dense or packed shapes.
        let mut plan = unsafe {
            self.prepare_resolved_with_schedule(
                stream,
                config,
                layouts,
                &sequences,
                q_shape,
                k_shape,
                metadata.cu_seqlens_q.is_some(),
                None,
                schedule,
                metadata.cu_seqlens_q.is_some()
                    || metadata.cu_seqlens_k.is_some()
                    || metadata.seqused_q.is_some()
                    || metadata.seqused_k.is_some()
                    || metadata.leftpad_k.is_some(),
                false,
                (metadata != SequenceMetadata::default()).then_some(metadata),
            )?
        };
        plan.training_compatible = true;
        plan.dense_training = metadata == SequenceMetadata::default();
        Ok(plan)
    }

    /// # Safety
    /// The sequence descriptors must fit the specified physical shapes. The
    /// query ranges must be disjoint and each referenced page must be valid.
    pub(super) unsafe fn prepare_resolved_with_schedule(
        &self,
        stream: &CudaStream,
        config: LowpConfig,
        layouts: StridedLayouts,
        sequences: &[Sequence],
        q_shape: [usize; 4],
        k_shape: [usize; 4],
        packed_q: bool,
        pages: Option<(&[i32], u32, u64)>,
        schedule: ScheduleOptions,
        varlen: bool,
        append_kv: bool,
        source: Option<SequenceMetadata<'_>>,
    ) -> Result<LowpPlan> {
        ensure!(
            self.module.as_cuda_module().context().as_ref() == stream.context().as_ref(),
            "attention module and stream must share a CUDA context"
        );
        let LowpConfig {
            batch_size,
            max_query_len,
            max_key_len,
            num_heads,
            num_kv_heads,
            head_dim,
            dtype,
            causal,
            scale,
            window_left,
            window_right,
            attention_chunk,
            softcap,
        } = config;
        ensure!(
            (8..=256).contains(&head_dim) && head_dim % 8 == 0,
            "head_dim must be a multiple of 8 in 8..=256"
        );
        ensure!(
            num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0,
            "num_heads must be a positive multiple of num_kv_heads"
        );
        let group = num_heads / num_kv_heads;
        let pack_gqa = group > 1;
        let head_groups = if pack_gqa { num_kv_heads } else { num_heads };
        ensure!(
            batch_size <= u16::MAX as usize && head_groups <= u16::MAX as usize,
            "attention batch or head groups exceed the CUDA grid limit"
        );
        let scale = scale.unwrap_or_else(|| (head_dim as f32).sqrt().recip());
        let softcap = softcap.unwrap_or(0.0);
        ensure!(scale.is_finite(), "attention scale must be finite");
        ensure!(
            softcap.is_finite() && softcap >= 0.0,
            "softcap must be finite and nonnegative"
        );

        let max_q = i32::try_from(max_query_len).context("max_query_len exceeds int32")? as u32;
        let max_k = i32::try_from(max_key_len).context("max_key_len exceeds int32")? as u32;
        ensure!(
            sequences.len() == batch_size,
            "expected one descriptor per query batch"
        );
        let [q_batches, q_extent, _, _] = q_shape;
        let page_table = pages
            .map(|(entries, _, _)| DeviceBuffer::from_host(stream, entries))
            .transpose()?;
        let spans = [
            tensor_span(q_shape, layouts.query, false)?,
            tensor_span(k_shape, layouts.key, false)?,
            tensor_span(k_shape, layouts.value, false)?,
            tensor_span(q_shape, layouts.output, true)?,
        ];
        let lse_elements = q_batches
            .checked_mul(q_extent)
            .and_then(|rows| rows.checked_mul(num_heads))
            .context("LSE size overflows usize")?;
        let mut problem = ForwardProblem {
            batch_size: batch_size as u32,
            num_heads: u32::try_from(num_heads).context("num_heads exceeds u32")?,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            max_seqlen_q: max_q,
            max_seqlen_k: max_k,
            global_empty_kv: u32::from(pages.is_none() && spans[1] == 0),
            total_q: u32::try_from(q_extent).context("query extent exceeds u32")?,
            dtype: dtype as u32,
            causal: 0,
            packed_q: u32::from(packed_q),
            page_size: pages.map_or(0, |(_, size, _)| size),
            q_strides: layouts.query.map(|s| s as u64),
            k_strides: layouts.key.map(|s| s as u64),
            v_strides: layouts.value.map(|s| s as u64),
            o_strides: layouts.output.map(|s| s as u64),
            scale,
            softcap,
            window_left: -1,
            window_right: -1,
            attention_chunk: 0,
            page_table: page_table
                .as_ref()
                .map_or(std::ptr::null(), |table| table.cu_deviceptr() as *const i32),
            page_table_batch_stride: pages.map_or(0, |(_, _, stride)| stride),
            pack_gqa: u32::from(pack_gqa),
        };
        problem.configure_mask(
            causal,
            checked_window(window_left)?,
            checked_window(window_right)?,
            i32::try_from(attention_chunk).context("attention_chunk exceeds int32")?,
        );

        let _extent = u32::try_from(
            max_query_len
                .checked_mul(if pack_gqa { group } else { 1 })
                .context("packed query grid extent overflows usize")?,
        )
        .context("packed query grid extent exceeds u32")?;
        let schedule = schedule::prepare(stream, &problem, sequences, schedule, varlen, append_kv)?;
        let device_problem = DeviceBuffer::from_host(stream, &[problem])?;
        let device_sequences = if let Some(source) = source.filter(|_| batch_size != 0) {
            // SAFETY: The original slices are validated against the dense or
            // packed extents before the matching resolved descriptors are built.
            unsafe { self.resolve_sequences(stream, &device_problem, &problem, source)? }
        } else {
            DeviceBuffer::from_host(stream, sequences)?
        };
        Ok(LowpPlan {
            problem: device_problem,
            sequences: device_sequences,
            descriptor: problem,
            page_table,
            spans,
            shapes: [q_shape, k_shape],
            training_compatible: false,
            dense_training: false,
            lse_elements,
            schedule,
        })
    }

    /// # Safety
    /// Source arrays must match the already validated problem and sequence
    /// extents, including all offsets, used lengths and padding.
    unsafe fn resolve_sequences(
        &self,
        stream: &CudaStream,
        problem: &DeviceBuffer<ForwardProblem>,
        descriptor: &ForwardProblem,
        source: SequenceMetadata<'_>,
    ) -> Result<DeviceBuffer<Sequence>> {
        let mut values = Vec::new();
        let offsets = [
            source.cu_seqlens_q,
            source.cu_seqlens_k,
            source.seqused_q,
            source.seqused_k,
            source.leftpad_k,
        ]
        .map(|slice| {
            slice.map(|slice| {
                let start = values.len();
                values.extend_from_slice(slice);
                start
            })
        });
        let arrays = DeviceBuffer::from_host(stream, &values)?;
        let base = arrays.cu_deviceptr() as *const i32;
        let [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, leftpad_k] = offsets
            .map(|offset| offset.map_or(std::ptr::null(), |offset| base.wrapping_add(offset)));
        let input = DeviceBuffer::from_host(
            stream,
            &[SequenceInput {
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                leftpad_k,
                kv_batch_idx: std::ptr::null(),
                dense_seqlen_q: descriptor.max_seqlen_q,
                dense_seqlen_k: descriptor.max_seqlen_k,
            }],
        )?;
        let batch = descriptor.batch_size;
        let output = DeviceBuffer::<Sequence>::zeroed(stream, batch as usize)?;
        let launch = self
            .metadata
            .prepare_resolve_sequences(LaunchConfig1D::new(batch.div_ceil(128), 128, 0))?;
        // SAFETY: Preparation owns every buffer until the stream synchronizes.
        // The validated source arrays and one-thread-per-batch launch bound reads
        // and writes to these allocations.
        let result = unsafe {
            self.metadata.resolve_sequences(
                stream,
                &launch,
                output.cu_deviceptr() as *mut Sequence,
                problem.cu_deviceptr() as *const ForwardProblem,
                input.cu_deviceptr() as *const SequenceInput,
            )
        };
        let sync = stream.synchronize();
        result?;
        sync?;
        Ok(output)
    }

    /// Enqueue attention over raw FP16 or BF16 encodings. Caller-owned output
    /// consists of the same encoding as Q, K and V. LSE always uses FP32.
    pub fn forward(
        &self,
        stream: &CudaStream,
        plan: &LowpPlan,
        query: &DeviceBuffer<u16>,
        key: &DeviceBuffer<u16>,
        value: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        lse: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        self.enqueue_forward(stream, plan, query, key, value, output, lse, None)
    }

    /// Copy normalized FP32 split outputs and split LSE into caller storage.
    /// Valid split/row ranges are defined by the plan's scheduler metadata.
    pub fn forward_with_partials(
        &self,
        stream: &CudaStream,
        plan: &LowpPlan,
        query: &DeviceBuffer<u16>,
        key: &DeviceBuffer<u16>,
        value: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        lse: &mut DeviceBuffer<f32>,
        partial_output: &mut DeviceBuffer<f32>,
        partial_lse: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        let [output_count, lse_count] = plan
            .schedule
            .partial_elements()
            .context("attention plan does not have split partials")?;
        let partial_output_id = partial_output.storage().allocation_id();
        let partial_lse_id = partial_lse.storage().allocation_id();
        let context = stream.context().as_ref();
        ensure!(
            partial_output.len() >= output_count
                && partial_lse.len() >= lse_count
                && partial_output.context().as_ref() == context
                && partial_lse.context().as_ref() == context,
            "invalid split partial buffer sizes or CUDA contexts"
        );
        ensure!(
            partial_output_id != partial_lse_id
                && [
                    query.storage(),
                    key.storage(),
                    value.storage(),
                    output.storage(),
                    lse.storage()
                ]
                .iter()
                .all(|storage| {
                    let id = storage.allocation_id();
                    id != partial_output_id && id != partial_lse_id
                }),
            "split partial storage must be distinct from inputs and final outputs"
        );
        self.enqueue_forward(
            stream,
            plan,
            query,
            key,
            value,
            output,
            lse,
            Some((partial_output, partial_lse)),
        )
    }

    fn enqueue_forward(
        &self,
        stream: &CudaStream,
        plan: &LowpPlan,
        query: &DeviceBuffer<u16>,
        key: &DeviceBuffer<u16>,
        value: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        lse: &mut DeviceBuffer<f32>,
        partials: Option<(&mut DeviceBuffer<f32>, &mut DeviceBuffer<f32>)>,
    ) -> Result<()> {
        self.validate_forward(stream, plan, query, key, value, output, lse)?;
        if plan.lse_elements == 0 {
            return Ok(());
        }
        let config = LaunchConfig3D::new(
            plan.schedule.grid(),
            (plan.schedule.block_threads(), 1, 1),
            plan.schedule.shared_bytes(),
        );
        let (decode_launch, general_launch) = if plan.schedule.uses_wide_decode() {
            (
                Some(self.module.prepare_flash_attention_decode_d128(config)?),
                None,
            )
        } else {
            (
                None,
                Some(self.module.prepare_flash_attention_lowp(config)?),
            )
        };
        let page_lease = plan
            .page_table
            .as_ref()
            .map(|table| table.storage().acquire(stream, false, false))
            .transpose()?;
        let leases = [
            query.storage().acquire(stream, false, false)?,
            key.storage().acquire(stream, false, false)?,
            value.storage().acquire(stream, false, false)?,
            output.storage().acquire(stream, true, false)?,
            lse.storage().acquire(stream, true, false)?,
            plan.problem.storage().acquire(stream, false, false)?,
            plan.sequences.storage().acquire(stream, false, false)?,
        ];
        let scheduled = plan.schedule.begin(stream)?;
        macro_rules! submit {
            ($kernel:ident, $launch:expr) => {
                // SAFETY: The plan bounds every address within the validated
                // spans, and leases keep storage alive until completion.
                unsafe {
                    self.module.$kernel(
                        stream,
                        $launch,
                        query.cu_deviceptr() as *const u16,
                        key.cu_deviceptr() as *const u16,
                        value.cu_deviceptr() as *const u16,
                        output.cu_deviceptr() as *mut u16,
                        lse.cu_deviceptr() as *mut f32,
                        plan.problem.cu_deviceptr() as *const ForwardProblem,
                        plan.sequences.cu_deviceptr() as *const Sequence,
                        scheduled.device_ptr(),
                    )
                }
            };
        }
        let submitted = if let Some(launch) = &decode_launch {
            submit!(flash_attention_decode_d128, launch)
        } else {
            submit!(flash_attention_lowp, general_launch.as_ref().unwrap())
        };
        let submitted = submitted.map_err(anyhow::Error::from).and_then(|()| {
            self.combine.finish_forward(
                stream,
                &plan.problem,
                &plan.sequences,
                &scheduled,
                output,
                lse,
            )?;
            if let Some((partial_output, partial_lse)) = partials {
                scheduled.copy_partials(stream, partial_output, partial_lse)?;
            }
            Ok(())
        });
        let scheduled_retained = scheduled.retain_until_complete(stream);
        let mut retained = completion::retain_until_complete(self.module.clone(), stream);
        for lease in leases.into_iter().chain(page_lease) {
            retained = retained.and(lease.retain_until_complete(stream));
        }
        submitted?;
        retained?;
        scheduled_retained?;
        Ok(())
    }
    pub(super) fn validate_forward(
        &self,
        stream: &CudaStream,
        plan: &LowpPlan,
        query: &DeviceBuffer<u16>,
        key: &DeviceBuffer<u16>,
        value: &DeviceBuffer<u16>,
        output: &DeviceBuffer<u16>,
        lse: &DeviceBuffer<f32>,
    ) -> Result<()> {
        let data = [query, key, value, output];
        ensure!(
            data.iter()
                .zip(plan.spans)
                .all(|(buffer, span)| buffer.len() >= span)
                && lse.len() >= plan.lse_elements,
            "attention buffers are smaller than their strided spans"
        );
        let context = stream.context().as_ref();
        ensure!(
            data.iter()
                .all(|buffer| buffer.context().as_ref() == context)
                && lse.context().as_ref() == context
                && plan.problem.context().as_ref() == context
                && plan.sequences.context().as_ref() == context
                && self.module.as_cuda_module().context().as_ref() == context,
            "attention module, plan, stream and buffers must share a CUDA context"
        );
        if plan.lse_elements == 0 {
            return Ok(());
        }
        let out_id = output.storage().allocation_id();
        let lse_id = lse.storage().allocation_id();
        ensure!(
            out_id != lse_id
                && [query, key, value].iter().all(|input| {
                    let id = input.storage().allocation_id();
                    id != out_id && id != lse_id
                }),
            "output and LSE storage must be disjoint from inputs and each other"
        );

        Ok(())
    }
}

fn checked_window(window: Option<usize>) -> Result<i32> {
    window.map_or(Ok(-1), |size| {
        i32::try_from(size).context("window exceeds int32")
    })
}

fn packed_extent(offsets: Option<&[i32]>, batch: usize, max_len: u32) -> Result<u32> {
    let Some(offsets) = offsets else {
        return Ok(max_len);
    };
    ensure!(
        offsets.len() == batch + 1 && offsets[0] == 0,
        "cumulative sequence offsets must start at zero and have batch_size + 1 entries"
    );
    ensure!(
        offsets.windows(2).all(|pair| pair[1]
            .checked_sub(pair[0])
            .is_some_and(|len| len >= 0 && len as u32 <= max_len)),
        "cumulative sequence offsets must be monotonic with lengths bounded by the maximum"
    );
    Ok(offsets[batch] as u32)
}

fn sequence_extent(offsets: Option<&[i32]>, batch: usize, max_len: u32) -> (u32, u32) {
    offsets.map_or((0, max_len), |offsets| {
        (
            offsets[batch] as u32,
            (offsets[batch + 1] - offsets[batch]) as u32,
        )
    })
}

pub(crate) fn tensor_span(shape: [usize; 4], strides: [usize; 3], writable: bool) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    let mut axes = [
        (shape[0], strides[0]),
        (shape[1], strides[1]),
        (shape[2], strides[2]),
    ];
    axes.sort_unstable_by_key(|&(_, stride)| stride);
    let width = shape[3];
    let mut span = width;
    let mut disjoint = true;
    for (len, stride) in axes {
        if len > 1 {
            ensure!(
                !writable || stride >= width,
                "output layout must have disjoint rows"
            );
            disjoint &= stride >= span;
            span = (len - 1)
                .checked_mul(stride)
                .and_then(|offset| span.checked_add(offset))
                .context("strided attention span overflows usize")?;
        }
    }
    if writable && !disjoint {
        // Sorted strides prove disjointness for ordinary layouts. Interleaved
        // sparse layouts may still be valid when that sufficient test fails.
        let [batches, rows, heads, _] = shape;
        let count = batches
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(heads))
            .context("output row count overflows usize")?;
        ensure!(
            count <= span / width,
            "output layout must have disjoint rows"
        );
        let [batch_stride, row_stride, head_stride] = strides;
        let mut starts = Vec::new();
        starts.try_reserve_exact(count)?;
        for batch in 0..batches {
            for row in 0..rows {
                for head in 0..heads {
                    starts.push(batch * batch_stride + row * row_stride + head * head_stride);
                }
            }
        }
        starts.sort_unstable();
        ensure!(
            starts.windows(2).all(|pair| pair[1] - pair[0] >= width),
            "output layout must have disjoint rows"
        );
    }
    Ok(span)
}

#[cfg(test)]
mod tests {
    use super::tensor_span;

    #[test]
    fn interleaved_output_rows_can_be_disjoint() {
        let shape = [1, 3, 2, 8];
        assert_eq!(tensor_span(shape, [0, 16, 24], true).unwrap(), 64);
        assert!(tensor_span(shape, [0, 16, 32], true).is_err());
        assert_eq!(tensor_span(shape, [0, 16, 32], false).unwrap(), 72);
    }
}
