//! SM8x FP16/BF16 attention backward, sharing the forward layout and LSE ABI.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cuda_core::{
    CudaContext, CudaStream, DeviceBuffer, LaunchConfig1D, LaunchConfig3D, completion,
};

use super::backward_kernel::kernels;
use super::lowp::{LowpPlan, tensor_span};
use super::metadata::{ForwardProblem, Sequence};

#[derive(Debug)]
pub struct LowpFlashAttentionBackward {
    module: kernels::LoadedModule,
    sm89: bool,
}

impl LowpFlashAttentionBackward {
    pub fn load(context: &Arc<CudaContext>) -> Result<Self> {
        let capability = context.compute_capability()?;
        ensure!(
            capability >= (8, 0),
            "low-precision attention backward requires SM80 or newer"
        );
        // SAFETY: The crate's CUDA Oxide bundle defines the launch ABI below.
        Ok(Self {
            module: unsafe { kernels::load(context)? },
            sm89: capability == (8, 9),
        })
    }

    /// Enqueue gradient computation using the corresponding forward buffer
    /// strides. The inputs are Q, K, V, O, dO in that order. The outputs are
    /// dQ, dK, dV, with Q/K/V strides, respectively. dO uses O strides.
    pub fn backward(
        &self,
        stream: &Arc<CudaStream>,
        plan: &LowpPlan,
        inputs: [&DeviceBuffer<u16>; 5],
        lse: &DeviceBuffer<f32>,
        outputs: [&mut DeviceBuffer<u16>; 3],
        deterministic: bool,
    ) -> Result<()> {
        let p = &plan.descriptor;
        self.backward_strided(
            stream,
            plan,
            inputs,
            lse,
            outputs,
            deterministic,
            p.o_strides.map(|x| x as usize),
            [p.q_strides, p.k_strides, p.v_strides].map(|axes| axes.map(|x| x as usize)),
        )
    }

    /// Enqueue gradient computation with independent dO and dQ/dK/dV layouts.
    /// Each layout gives element strides in B/S/H order. The last dimension
    /// is contiguous, and packed tensors ignore the batch stride.
    ///
    /// Gradient elements are accumulated in FP32 and rounded to the input dtype.
    /// Deterministic mode uses an ordered accumulation. Unused physical rows receive zero. The gaps between
    /// logical rows are preserved. dQ/dK/dV must be distinct and must have
    /// internally non-overlapping layouts. Deterministic mode follows the
    /// reference's restriction to rounded head dimensions below 256.
    pub fn backward_strided(
        &self,
        stream: &Arc<CudaStream>,
        plan: &LowpPlan,
        inputs: [&DeviceBuffer<u16>; 5],
        lse: &DeviceBuffer<f32>,
        outputs: [&mut DeviceBuffer<u16>; 3],
        deterministic: bool,
        dout_strides: [usize; 3],
        gradient_strides: [[usize; 3]; 3],
    ) -> Result<()> {
        let p = &plan.descriptor;
        ensure!(
            plan.training_compatible && p.page_size == 0,
            "attention backward requires a non-cache training plan"
        );
        ensure!(
            p.attention_chunk == 0,
            "attention backward does not support attention_chunk"
        );
        ensure!(
            !deterministic || p.head_dim <= 192,
            "deterministic attention backward does not support rounded head dimension 256"
        );
        ensure!(
            p.num_heads <= u16::MAX as u32 && p.num_kv_heads <= u16::MAX as u32,
            "backward head counts exceed the CUDA grid limit"
        );
        let context = stream.context().as_ref();
        ensure!(
            inputs
                .iter()
                .all(|buffer| buffer.context().as_ref() == context)
                && outputs
                    .iter()
                    .all(|buffer| buffer.context().as_ref() == context)
                && lse.context().as_ref() == context
                && plan.problem.context().as_ref() == context
                && plan.sequences.context().as_ref() == context
                && self.module.as_cuda_module().context().as_ref() == context,
            "backward module, plan, stream and buffers must share a CUDA context"
        );

        let [q_shape, kv_shape] = plan.shapes;
        let shapes = [q_shape, kv_shape, kv_shape];
        let dout_span = tensor_span(q_shape, dout_strides, false)?;
        ensure!(
            inputs
                .iter()
                .zip(plan.spans.into_iter().chain([dout_span]))
                .all(|(buffer, span)| buffer.len() >= span)
                && lse.len() >= plan.lse_elements(),
            "backward operands are smaller than their strided spans"
        );
        let mut spans = [0; 3];
        let mut elements = [0; 3];
        for index in 0..3 {
            spans[index] = tensor_span(shapes[index], gradient_strides[index], true)?;
            elements[index] = shapes[index]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .context("gradient element count overflows usize")?;
            ensure!(
                outputs[index].len() >= spans[index],
                "gradient buffer is smaller than its strided span"
            );
            if spans[index] == 0 {
                continue;
            }
            let allocation = outputs[index].storage().allocation_id();
            ensure!(
                inputs
                    .iter()
                    .all(|buffer| buffer.storage().allocation_id() != allocation)
                    && lse.storage().allocation_id() != allocation
                    && outputs[..index]
                        .iter()
                        .zip(&spans[..index])
                        .all(|(buffer, &span)| {
                            span == 0 || buffer.storage().allocation_id() != allocation
                        }),
                "gradient outputs must have separate storage from operands and each other"
            );
        }
        let workspace_count = spans
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .context("gradient workspace size overflows usize")?;
        if workspace_count == 0 {
            return Ok(());
        }
        let run_tiles = plan.lse_elements() > 0 && plan.spans[1] > 0;
        let stats_count = if run_tiles { plan.lse_elements() } else { 0 };

        // SAFETY: All allocation, memset, kernel reads/writes, and tracked
        // retirement use this one stream. Preprocess publishes stats for
        // every active row before the two gradient launches read them.
        let mut workspace =
            unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, workspace_count)? };
        let stats = unsafe { DeviceBuffer::<[f32; 2]>::uninitialized_async(stream, stats_count)? };
        workspace.zero_async(stream)?;

        let mut leases = Vec::with_capacity(13);
        for buffer in inputs {
            if !buffer.is_empty() {
                leases.push(buffer.storage().acquire(stream, false, false)?);
            }
        }
        for (buffer, span) in outputs.iter().zip(spans) {
            if span != 0 {
                leases.push(buffer.storage().acquire(stream, true, false)?);
            }
        }
        leases.push(workspace.storage().acquire(stream, true, false)?);
        if run_tiles {
            leases.push(lse.storage().acquire(stream, false, false)?);
            leases.push(stats.storage().acquire(stream, true, false)?);
            leases.push(plan.problem.storage().acquire(stream, false, false)?);
            leases.push(plan.sequences.storage().acquire(stream, false, false)?);
        }

        let [q, k, v, o, dout] = inputs.map(|buffer| buffer.cu_deviceptr() as *const u16);
        let strides = gradient_strides.map(|axes| axes.map(|x| x as u64));
        let [db, ds, dh] = dout_strides.map(|x| x as u64);
        let [[dqb, dqs, dqh], [dkb, dks, dkh], [dvb, dvs, dvh]] = strides;
        let outputs = outputs.map(|buffer| buffer.cu_deviceptr() as *mut u16);
        let problem = plan.problem.cu_deviceptr() as *const ForwardProblem;
        let sequences = plan.sequences.cu_deviceptr() as *const Sequence;
        let stats = stats.cu_deviceptr() as *mut [f32; 2];
        let work = workspace.cu_deviceptr() as *mut f32;
        let grads = [
            work,
            work.wrapping_add(spans[0]),
            work.wrapping_add(spans[0] + spans[1]),
        ];
        let dense_strides = |[_, rows, heads, dim]: [usize; 4]| {
            [
                rows as u64 * heads as u64 * dim as u64,
                heads as u64 * dim as u64,
                dim as u64,
            ]
        };
        let q_dense = dense_strides(q_shape);
        let kv_dense = dense_strides(kv_shape);
        let fused = self.sm89
            && !deterministic
            && plan.dense_training
            && p.head_dim == 128
            && p.num_heads > p.num_kv_heads
            && p.causal != 0
            && p.window_left < 0
            && p.softcap == 0.0
            && p.max_seqlen_q == p.max_seqlen_k
            && p.max_seqlen_k % 32 == 0
            && [p.q_strides, p.k_strides, p.v_strides, p.o_strides]
                == [q_dense, kv_dense, kv_dense, q_dense]
            && [db, ds, dh] == q_dense
            && strides == [q_dense, kv_dense, kv_dense]
            && inputs
                .into_iter()
                .all(|buffer| buffer.cu_deviceptr() % 16 == 0);
        let work_block = (128, 1, 1);
        let submitted = (|| -> Result<()> {
            if run_tiles {
                let slabs = p.head_dim.div_ceil(64);
                let q_ctas = p.max_seqlen_q.div_ceil(64) * slabs;
                let k_ctas = p.max_seqlen_k.div_ceil(64) * slabs;
                let pre = self
                    .module
                    .prepare_backward_preprocess(LaunchConfig3D::new(
                        (p.max_seqlen_q.div_ceil(4), p.num_heads, p.batch_size),
                        work_block,
                        0,
                    ))?;
                // SAFETY: The plan bounds every source and destination.
                // Stream order publishes the row statistics before the gradient passes.
                unsafe {
                    self.module.backward_preprocess(
                        stream,
                        &pre,
                        o,
                        dout,
                        lse.cu_deviceptr() as *const f32,
                        stats,
                        problem,
                        sequences,
                        db,
                        ds,
                        dh,
                    )?;
                }
                if fused {
                    let launch = self
                        .module
                        .prepare_backward_fused_d128(LaunchConfig3D::new(
                            (p.max_seqlen_k / 32, p.num_heads, p.batch_size),
                            work_block,
                            0,
                        ))?;
                    // SAFETY: The dense layout and sequence predicates above match the
                    // fused kernel's indexing. Stream order publishes zeroed FP32 gradients.
                    unsafe {
                        self.module.backward_fused_d128(
                            stream, &launch, q, k, v, dout, stats, grads[0], grads[1], grads[2],
                            problem, sequences, ds,
                        )?;
                    }
                } else {
                    let dq_launch = self.module.prepare_backward_query(LaunchConfig3D::new(
                        (q_ctas, p.num_heads, p.batch_size),
                        work_block,
                        0,
                    ))?;
                    let kv_launch = self.module.prepare_backward_kv(LaunchConfig3D::new(
                        (k_ctas, p.num_kv_heads, p.batch_size),
                        work_block,
                        0,
                    ))?;
                    // SAFETY: Each tile owns a disjoint FP32 slice of the checked spans.
                    unsafe {
                        self.module.backward_query(
                            stream, &dq_launch, q, k, v, dout, stats, grads[0], problem, sequences,
                            db, ds, dh, dqb, dqs, dqh,
                        )?;
                        self.module.backward_kv(
                            stream, &kv_launch, q, k, v, dout, stats, grads[1], grads[2], problem,
                            sequences, db, ds, dh, dkb, dks, dkh, dvb, dvs, dvh,
                        )?;
                    }
                }
            }
            for i in 0..3 {
                if elements[i] == 0 {
                    continue;
                }
                let blocks = u32::try_from(elements[i].div_ceil(256))
                    .context("gradient postprocess grid exceeds u32")?;
                let post = self
                    .module
                    .prepare_backward_postprocess(LaunchConfig1D::new(blocks, 256, 0))?;
                let [_, rows, heads, dim] = shapes[i].map(|x| x as u64);
                let [b, s, h] = strides[i];
                // SAFETY: All rows have unique destinations in the checked
                // span, and workspace is zeroed or written before this cast.
                unsafe {
                    self.module.backward_postprocess(
                        stream,
                        &post,
                        grads[i],
                        outputs[i],
                        elements[i] as u64,
                        rows,
                        heads,
                        dim,
                        b,
                        s,
                        h,
                        p.dtype,
                    )?;
                }
            }
            Ok(())
        })();

        let mut retained = completion::retain_until_complete(self.module.clone(), stream);
        for lease in leases {
            retained = retained.and(lease.retain_until_complete(stream));
        }
        submitted?;
        retained?;
        Ok(())
    }
}
