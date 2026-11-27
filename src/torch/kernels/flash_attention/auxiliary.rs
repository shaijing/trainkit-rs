use anyhow::{Context, Result, bail, ensure};
use tch::{Device, Kind, Tensor};

use crate::kernels::flash_attention::lowp::{
    LowpConfig, LowpDType, LowpPlan, SequenceMetadata, StridedLayouts, tensor_span,
};
use crate::kernels::flash_attention::schedule::{
    AttentionCombine, CombineConfig, CombineOutput, ScheduleOptions, SchedulerMetadata,
};

use super::{FlashAttentionOptions, flash_attn, shape_and_strides, with_current_cuda, wrap};

/// Int32 sequence tensors on the same device as Q. Preparing reusable
/// metadata copies these small arrays to the host for bounds validation.
#[derive(Clone, Copy, Default)]
pub struct SequenceTensorMetadata<'a> {
    pub cu_seqlens_q: Option<&'a Tensor>,
    pub cu_seqlens_k: Option<&'a Tensor>,
    pub seqused_q: Option<&'a Tensor>,
    pub seqused_k: Option<&'a Tensor>,
    pub leftpad_k: Option<&'a Tensor>,
}

/// Independent Q/K/V with the PyTorch int32 tensor metadata layout.
pub fn flash_attn_with_tensor_metadata(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    options: FlashAttentionOptions,
    metadata: SequenceTensorMetadata<'_>,
) -> Result<(Tensor, Tensor)> {
    let copy = |array: Option<&Tensor>| -> Result<Option<Vec<i32>>> {
        array
            .map(|array| {
                ensure!(
                    array.device() == q.device()
                        && array.kind() == Kind::Int
                        && array.dim() == 1
                        && array.is_contiguous(),
                    "sequence metadata must be contiguous int32 on the query device"
                );
                Ok(Vec::<i32>::try_from(&array.f_to_device(Device::Cpu)?)?)
            })
            .transpose()
    };
    let cu_seqlens_q = copy(metadata.cu_seqlens_q)?;
    let cu_seqlens_k = copy(metadata.cu_seqlens_k)?;
    let seqused_q = copy(metadata.seqused_q)?;
    let seqused_k = copy(metadata.seqused_k)?;
    let leftpad_k = copy(metadata.leftpad_k)?;
    flash_attn(
        q,
        k,
        v,
        options,
        SequenceMetadata {
            cu_seqlens_q: cu_seqlens_q.as_deref(),
            cu_seqlens_k: cu_seqlens_k.as_deref(),
            seqused_q: seqused_q.as_deref(),
            seqused_k: seqused_k.as_deref(),
            leftpad_k: leftpad_k.as_deref(),
        },
    )
}

/// Reusable SM8x scheduler metadata and workspace for inference tensors.
pub struct PreparedAttention {
    device: usize,
    kind: Kind,
    layouts: StridedLayouts,
    packed: [bool; 2],
    plan: LowpPlan,
}

pub fn get_scheduler_metadata(
    device: usize,
    config: LowpConfig,
    layouts: StridedLayouts,
    metadata: SequenceMetadata<'_>,
    schedule: ScheduleOptions,
) -> Result<PreparedAttention> {
    with_current_cuda(device, |modules, stream| {
        let plan = modules
            .forward
            .prepare_with_schedule(stream, config, layouts, metadata, schedule)?;
        let kind = match config.dtype {
            LowpDType::F16 => Kind::Half,
            LowpDType::BF16 => Kind::BFloat16,
        };
        Ok(PreparedAttention {
            device,
            kind,
            layouts,
            plan,
            packed: [
                metadata.cu_seqlens_q.is_some(),
                metadata.cu_seqlens_k.is_some(),
            ],
        })
    })
}

impl PreparedAttention {
    pub fn scheduler_metadata(&self) -> &SchedulerMetadata {
        self.plan.scheduler_metadata()
    }

    /// Forward on PyTorch's current stream using the prepared shapes and strides.
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let [q_shape, k_shape] = self.plan.shapes;
        let inputs = [q, k, v];
        let spans = [
            (q_shape, self.layouts.query, self.packed[0]),
            (k_shape, self.layouts.key, self.packed[1]),
            (k_shape, self.layouts.value, self.packed[1]),
        ]
        .into_iter()
        .zip(inputs)
        .map(|((shape, strides, packed), tensor)| {
            ensure!(
                !tensor.requires_grad(),
                "prepared scheduling entry is inference-only"
            );
            ensure!(
                shape_and_strides(tensor)? == (shape, strides)
                    && tensor.dim() == if packed { 3 } else { 4 },
                "tensor shape or stride differs from prepared attention"
            );
            tensor_span(shape, strides, false)
        })
        .collect::<Result<Vec<_>>>()?;
        let device = Device::Cuda(self.device);
        let [b, s, h, _] = q_shape.map(|n| n as i64);
        let [sb, ss, sh] = self.layouts.output.map(i64::try_from);
        let size = q.size();
        let stride = [sb?, ss?, sh?, 1];
        let offset = usize::from(self.packed[0]);
        let output_span = tensor_span(q_shape, self.layouts.output, true)?;
        with_current_cuda(self.device, |modules, stream| {
            let output =
                Tensor::f_empty_strided(size.as_slice(), &stride[offset..], (self.kind, device))?;
            let lse = if self.packed[0] {
                Tensor::f_empty([h, s], (Kind::Float, device))?
            } else {
                Tensor::f_empty([b, h, s], (Kind::Float, device))?
            };
            let ctx = &modules.context;
            let q = wrap::<u16>(q, ctx, spans[0], self.kind)?;
            let k = wrap::<u16>(k, ctx, spans[1], self.kind)?;
            let v = wrap::<u16>(v, ctx, spans[2], self.kind)?;
            let mut o = wrap::<u16>(&output, ctx, output_span, self.kind)?;
            let mut lse_buffer = wrap::<f32>(&lse, ctx, lse.numel(), Kind::Float)?;
            modules
                .forward
                .forward(stream, &self.plan, &q, &k, &v, &mut o, &mut lse_buffer)?;
            Ok((output, lse))
        })
    }
}

/// Combine FP32 split outputs [split,B,S,H,D] and LSE [split,B,S,H].
/// The returned LSE has shape [B,S,H] with unit sequence stride.
pub fn flash_attn_combine(
    partial_output: &Tensor,
    partial_lse: &Tensor,
    output_kind: Option<Kind>,
) -> Result<(Tensor, Tensor)> {
    let Device::Cuda(device) = partial_output.device() else {
        bail!("combine requires CUDA")
    };
    ensure!(
        !partial_output.requires_grad() && !partial_lse.requires_grad(),
        "attention combine is inference-only"
    );
    let size = partial_output.size();
    let [splits, batch, query, heads, dim] = <[i64; 5]>::try_from(size.as_slice())
        .map_err(|_| anyhow::anyhow!("invalid split output shape"))?;
    ensure!(
        partial_lse.size() == [splits, batch, query, heads],
        "invalid split LSE shape"
    );
    let [split_s, batch_s, query_s, head_s, channel] =
        <[i64; 5]>::try_from(partial_output.stride())
            .map_err(|_| anyhow::anyhow!("invalid split output strides"))?;
    let lse_stride = partial_lse.stride();
    ensure!(
        channel == 1 && lse_stride[2] == 1,
        "invalid split output or LSE layout"
    );
    let kind = output_kind.unwrap_or(Kind::Float);
    ensure!(
        matches!(kind, Kind::Float | Kind::Half | Kind::BFloat16),
        "invalid combine output dtype"
    );
    let [num_splits, batch_size, query_len, num_heads, head_dim] =
        [splits, batch, query, heads, dim].map(|n| n as usize);
    let input_span = |tensor: &Tensor| -> Result<usize> {
        if tensor.numel() == 0 {
            return Ok(0);
        }
        tensor
            .size()
            .into_iter()
            .zip(tensor.stride())
            .try_fold(1usize, |span, (size, stride)| {
                usize::try_from(size - 1)?
                    .checked_mul(usize::try_from(stride)?)
                    .and_then(|offset| span.checked_add(offset))
                    .context("combine tensor span overflows usize")
            })
    };
    with_current_cuda(device, |modules, stream| {
        let device_kind = Device::Cuda(device);
        let output = Tensor::f_empty([batch, query, heads, dim], (kind, device_kind))?;
        let lse = Tensor::f_empty([batch, heads, query], (Kind::Float, device_kind))?;
        let (_, output_strides) = shape_and_strides(&output)?;
        let ctx = &modules.context;
        let oacc = wrap::<f32>(
            partial_output,
            ctx,
            input_span(partial_output)?,
            Kind::Float,
        )?;
        let lacc = wrap::<f32>(partial_lse, ctx, input_span(partial_lse)?, Kind::Float)?;
        let mut stats = wrap::<f32>(&lse, ctx, lse.numel(), Kind::Float)?;
        let config = CombineConfig {
            num_splits,
            batch_size,
            query_len,
            num_heads,
            head_dim,
            partial_output_strides: [split_s, batch_s, query_s, head_s].map(|s| s as usize),
            partial_lse_strides: std::array::from_fn(|i| lse_stride[i] as usize),
            output_strides,
        };
        let combine = AttentionCombine::load(ctx)?;
        match kind {
            Kind::Float => {
                let mut out = wrap::<f32>(&output, ctx, output.numel(), kind)?;
                combine.combine(
                    stream,
                    &oacc,
                    &lacc,
                    CombineOutput::F32(&mut out),
                    &mut stats,
                    config,
                )?;
            }
            Kind::Half | Kind::BFloat16 => {
                let mut out = wrap::<u16>(&output, ctx, output.numel(), kind)?;
                let dtype = if kind == Kind::Half {
                    LowpDType::F16
                } else {
                    LowpDType::BF16
                };
                combine.combine(
                    stream,
                    &oacc,
                    &lacc,
                    CombineOutput::Lowp {
                        buffer: &mut out,
                        dtype,
                    },
                    &mut stats,
                    config,
                )?;
            }
            _ => unreachable!("validated combine dtype"),
        }
        Ok((output, lse.transpose(1, 2)))
    })
}
