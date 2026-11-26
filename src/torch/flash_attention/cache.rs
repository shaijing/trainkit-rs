use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use tch::{Device, Kind, Tensor};

use crate::kernels::flash_attention::cache::{
    CacheAppend, CacheAppendConfig, CacheMetadata, LowpFlashAttentionCache, RotaryConfig,
};
use crate::kernels::flash_attention::lowp::{LowpConfig, LowpDType, StridedLayouts, tensor_span};
use crate::kernels::flash_attention::schedule::ScheduleOptions;

use super::{FlashAttentionOptions, bump_versions, shape_and_strides, with_current_cuda, wrap};

pub struct TensorRotary<'a> {
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub interleaved: bool,
    pub positions: Option<&'a [i32]>,
}

pub struct CacheAppendTensors<'a> {
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub cu_seqlens_k_new: Option<&'a [i32]>,
    pub rotary: Option<TensorRotary<'a>>,
}

thread_local! {
    static CACHE_MODULES: RefCell<HashMap<usize, LowpFlashAttentionCache>> =
        RefCell::new(HashMap::new());
}

/// Inference attention over a contiguous or paged KV cache on PyTorch's
/// current CUDA stream. O follows the query shape and LSE is BHS or packed HT.
/// Q and appended K/V can be packed when their cumulative offsets are passed.
/// For paged cache storage, options.max_key_len specifies logical capacity in
/// tokens, including positions before left padding.
pub fn flash_attn_with_kvcache(
    query: &Tensor,
    key: &mut Tensor,
    value: &mut Tensor,
    options: FlashAttentionOptions,
    metadata: CacheMetadata<'_>,
    append: Option<CacheAppendTensors<'_>>,
    schedule: ScheduleOptions,
) -> Result<(Tensor, Tensor)> {
    let Device::Cuda(device) = query.device() else {
        bail!("FlashAttention cache requires CUDA");
    };
    let kind = query.kind();
    let dtype = match kind {
        Kind::Half => LowpDType::F16,
        Kind::BFloat16 => LowpDType::BF16,
        _ => bail!("FlashAttention cache requires FP16 or BF16"),
    };
    let device_type = Device::Cuda(device);
    let validate = |tensor: &Tensor| {
        ensure!(
            tensor.device() == device_type && tensor.kind() == kind,
            "cache tensors must all share the CUDA device and dtype"
        );
        ensure!(
            !tensor.requires_grad(),
            "FlashAttention cache only supports inference tensors without gradients"
        );
        Ok(())
    };
    for tensor in [query, &*key, &*value] {
        validate(tensor)?;
    }

    let (q_shape, q_strides) = shape_and_strides(query)?;
    let (k_shape, k_strides) = shape_and_strides(key)?;
    let (v_shape, v_strides) = shape_and_strides(value)?;
    let [q_batches, q_extent, num_heads, head_dim] = q_shape;
    let [k_batches, k_extent, num_kv_heads, k_dim] = k_shape;
    ensure!(
        key.dim() == 4 && value.dim() == 4 && k_shape == v_shape && k_dim == head_dim,
        "K and V cache storage must have the same BSHD or paged shape and match query head_dim"
    );
    let (batch_size, max_query_len) = if let Some(offsets) = metadata.cu_seqlens_q {
        ensure!(
            query.dim() == 3,
            "packed Q must have shape [total_q, heads, head_dim]"
        );
        let batch = packed_batch(offsets, q_extent)?;
        (
            batch,
            options
                .max_query_len
                .context("packed Q requires max_query_len")?,
        )
    } else {
        ensure!(
            query.dim() == 4,
            "dense Q must have shape [batch, query_len, heads, head_dim]"
        );
        ensure!(
            options
                .max_query_len
                .is_none_or(|length| length == q_extent),
            "dense max_query_len must equal the query tensor length"
        );
        (q_batches, q_extent)
    };
    let max_key_len = if let Some(table) = metadata.page_table {
        ensure!(
            k_batches == table.page_count && k_extent == table.page_size,
            "page table metadata does not match K/V cache shape"
        );
        options
            .max_key_len
            .context("paged KV requires max_key_len")?
    } else {
        ensure!(
            k_batches == metadata.cache_batches
                && options.max_key_len.is_none_or(|length| length == k_extent),
            "dense cache batch or capacity does not match K/V tensors"
        );
        k_extent
    };

    let q_span = tensor_span(q_shape, q_strides, false)?;
    let k_span = tensor_span(k_shape, k_strides, false)?;
    let v_span = tensor_span(v_shape, v_strides, false)?;
    let append = append
        .map(|tensors| -> Result<_> {
            validate(tensors.key)?;
            validate(tensors.value)?;
            let (new_k_shape, new_k_strides) = shape_and_strides(tensors.key)?;
            let (new_v_shape, new_v_strides) = shape_and_strides(tensors.value)?;
            let [new_batches, new_extent, new_heads, new_dim] = new_k_shape;
            ensure!(
                new_k_shape == new_v_shape
                    && tensors.key.dim() == tensors.value.dim()
                    && new_heads == num_kv_heads
                    && new_dim == head_dim,
                "new K and V must match one another and the cache head shape"
            );
            if let Some(offsets) = tensors.cu_seqlens_k_new {
                ensure!(
                    tensors.key.dim() == 3 && packed_batch(offsets, new_extent)? == batch_size,
                    "packed new K/V must match the query batch"
                );
            } else {
                ensure!(
                    tensors.key.dim() == 4 && new_batches == batch_size,
                    "dense new K/V must match the query batch"
                );
            }
            let rotary = tensors
                .rotary
                .as_ref()
                .map(|rotary| -> Result<_> {
                    validate(rotary.cos)?;
                    validate(rotary.sin)?;
                    let (rows, half_dim) = rotary.cos.size2()?;
                    ensure!(
                        rotary.sin.size().as_slice() == [rows, half_dim]
                            && rotary.cos.is_contiguous()
                            && rotary.sin.is_contiguous(),
                        "rotary cos and sin must be contiguous and have matching shapes"
                    );
                    let table_len = usize::try_from(rows)?;
                    let half_dim = usize::try_from(half_dim)?;
                    let dim = half_dim
                        .checked_mul(2)
                        .context("rotary dimension overflows")?;
                    let span = table_len
                        .checked_mul(half_dim)
                        .context("rotary table span overflows")?;
                    Ok((
                        RotaryConfig {
                            dim,
                            table_len,
                            interleaved: rotary.interleaved,
                            positions: rotary.positions,
                        },
                        span,
                    ))
                })
                .transpose()?;
            let config = CacheAppendConfig {
                new_key_len: new_extent,
                cu_seqlens_k_new: tensors.cu_seqlens_k_new,
                key_strides: new_k_strides,
                value_strides: new_v_strides,
                rotary: rotary.map(|(config, _)| config),
            };
            let k_span = tensor_span(new_k_shape, new_k_strides, false)?;
            let v_span = tensor_span(new_v_shape, new_v_strides, false)?;
            Ok((
                tensors,
                config,
                k_span,
                v_span,
                rotary.map(|(_, span)| span),
            ))
        })
        .transpose()?;

    let output = Tensor::f_empty(query.size(), (kind, device_type))?;
    let lse_shape = if metadata.cu_seqlens_q.is_some() {
        vec![i64::try_from(num_heads)?, i64::try_from(q_extent)?]
    } else {
        vec![
            i64::try_from(batch_size)?,
            i64::try_from(num_heads)?,
            i64::try_from(q_extent)?,
        ]
    };
    let lse = Tensor::f_empty(&lse_shape, (Kind::Float, device_type))?;
    let (_, o_strides) = shape_and_strides(&output)?;
    let layouts = StridedLayouts {
        query: q_strides,
        key: k_strides,
        value: v_strides,
        output: o_strides,
    };
    let config = LowpConfig {
        batch_size,
        max_query_len,
        max_key_len,
        num_heads,
        num_kv_heads,
        head_dim,
        dtype,
        causal: options.causal,
        scale: options.scale,
        window_left: options.window_left,
        window_right: options.window_right,
        attention_chunk: options.attention_chunk,
        softcap: options.softcap,
    };

    with_current_cuda(device, |modules, stream| {
        CACHE_MODULES.with_borrow_mut(|cache_modules| {
            if let std::collections::hash_map::Entry::Vacant(entry) = cache_modules.entry(device) {
                entry.insert(LowpFlashAttentionCache::load(&modules.context)?);
            }
            let cache = &cache_modules[&device];
            let plan = cache.prepare_with_schedule(
                &modules.forward,
                stream,
                config,
                layouts,
                metadata,
                append.as_ref().map(|(_, config, ..)| *config),
                schedule,
            )?;
            if plan.updates_cache() {
                let (tensors, _, new_k_span, new_v_span, rotary_span) =
                    append.as_ref().expect("prepared append");
                let key_range = address_range(key, k_span)?;
                let value_range = address_range(value, v_span)?;
                let inputs = [
                    Some(address_range(query, q_span)?),
                    Some(address_range(tensors.key, *new_k_span)?),
                    Some(address_range(tensors.value, *new_v_span)?),
                    tensors
                        .rotary
                        .as_ref()
                        .zip(*rotary_span)
                        .map(|(t, span)| address_range(t.cos, span))
                        .transpose()?,
                    tensors
                        .rotary
                        .as_ref()
                        .zip(*rotary_span)
                        .map(|(t, span)| address_range(t.sin, span))
                        .transpose()?,
                ];
                ensure!(
                    !overlap(&key_range, &value_range)
                        && inputs.iter().flatten().all(|range| {
                            !overlap(&key_range, range) && !overlap(&value_range, range)
                        }),
                    "KV cache destinations must be disjoint from each other and the append inputs"
                );
            }

            let mut cache_k = wrap(key, &modules.context, k_span, kind)?;
            let mut cache_v = wrap(value, &modules.context, v_span, kind)?;
            let query = wrap(query, &modules.context, q_span, kind)?;
            let mut o = wrap(
                &output,
                &modules.context,
                tensor_span(q_shape, o_strides, true)?,
                kind,
            )?;
            let mut lse_buffer = wrap(&lse, &modules.context, plan.lse_elements(), Kind::Float)?;
            let new = append
                .as_ref()
                .map(
                    |(tensors, _, new_k_span, new_v_span, rotary_span)| -> Result<_> {
                        let k = wrap(tensors.key, &modules.context, *new_k_span, kind)?;
                        let v = wrap(tensors.value, &modules.context, *new_v_span, kind)?;
                        let rotary = tensors
                            .rotary
                            .as_ref()
                            .zip(*rotary_span)
                            .map(|(rotary, span)| -> Result<_> {
                                Ok((
                                    wrap(rotary.cos, &modules.context, span, kind)?,
                                    wrap(rotary.sin, &modules.context, span, kind)?,
                                ))
                            })
                            .transpose()?;
                        Ok((k, v, rotary))
                    },
                )
                .transpose()?;
            let append = new.as_ref().map(|(key, value, rotary)| CacheAppend {
                key,
                value,
                rotary: rotary.as_ref().map(|(cos, sin)| (cos, sin)),
            });
            if plan.updates_cache() {
                // Increment before submitting writes so an asynchronous
                // failure cannot leave mutated storage with a stale version.
                bump_versions(key, value)?;
            }
            cache.forward(
                &modules.forward,
                stream,
                &plan,
                &query,
                &mut cache_k,
                &mut cache_v,
                &mut o,
                &mut lse_buffer,
                append,
            )?;
            Ok((output, lse))
        })
    })
}

fn packed_batch(offsets: &[i32], total: usize) -> Result<usize> {
    ensure!(
        offsets
            .last()
            .and_then(|&offset| usize::try_from(offset).ok())
            == Some(total),
        "last packed offset must equal the physical tensor length"
    );
    Ok(offsets.len() - 1)
}

fn address_range(tensor: &Tensor, elements: usize) -> Result<Range<usize>> {
    let start = tensor.data_ptr() as usize;
    let end = elements
        .checked_mul(2)
        .and_then(|bytes| start.checked_add(bytes))
        .context("tensor address range overflows usize")?;
    Ok(start..end)
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}
