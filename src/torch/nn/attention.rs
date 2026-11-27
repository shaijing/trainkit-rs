//! Attention operators provided by LibTorch.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail, ensure};
use tch::{Device, Tensor};

use crate::torch::backends::SdpBackend;

#[repr(C)]
struct RawInputs {
    query: *const c_void,
    key: *const c_void,
    value: *const c_void,
}

impl RawInputs {
    fn new(query: &Tensor, key: &Tensor, value: &Tensor) -> Self {
        Self {
            query: query.as_ptr().cast(),
            key: key.as_ptr().cast(),
            value: value.as_ptr().cast(),
        }
    }
}

#[repr(C)]
struct RawSdpaOptions {
    mask: *const c_void,
    dropout_p: f64,
    scale: f64,
    has_scale: bool,
    causal: bool,
    enable_gqa: bool,
}

#[repr(C)]
struct RawFlashOptions {
    cu_seqlens_q: *const c_void,
    cu_seqlens_k: *const c_void,
    seqused_k: *const c_void,
    alibi_slopes: *const c_void,
    block_table: *const c_void,
    max_q: i64,
    max_k: i64,
    window_left: i64,
    window_right: i64,
    num_splits: i64,
    dropout_p: f64,
    scale: f64,
    has_scale: bool,
    causal: bool,
    return_debug_mask: bool,
}

#[repr(C)]
struct RawEfficientBackward {
    grad_output: *const c_void,
    output: *const c_void,
    logsumexp: *const c_void,
    philox_seed: *const c_void,
    philox_offset: *const c_void,
    grad_input_mask: [bool; 4],
}

unsafe extern "C" {
    fn trainkit_sdpa(
        input: &RawInputs,
        options: &RawSdpaOptions,
        out: *mut c_void,
    ) -> *const c_char;
    fn trainkit_sdpa_backend(
        input: &RawInputs,
        options: &RawSdpaOptions,
        out: &mut i64,
    ) -> *const c_char;
    fn trainkit_sdpa_math(
        input: &RawInputs,
        options: &RawSdpaOptions,
        out: *const *mut c_void,
    ) -> *const c_char;
    fn trainkit_sdpa_flash_cpu(
        input: &RawInputs,
        options: &RawSdpaOptions,
        out: *const *mut c_void,
    ) -> *const c_char;
    fn trainkit_native_flash_attention_forward(
        input: &RawInputs,
        options: &RawFlashOptions,
        descales: *const RawInputs,
        out: *const *mut c_void,
    ) -> *const c_char;
    fn trainkit_sdpa_flash_cuda(
        input: &RawInputs,
        options: &RawSdpaOptions,
        descales: *const RawInputs,
        return_debug_mask: bool,
        out: *const *mut c_void,
        max_lengths: *mut i64,
    ) -> *const c_char;
    fn trainkit_sdpa_cudnn(
        input: &RawInputs,
        options: &RawSdpaOptions,
        compute_logsumexp: bool,
        return_debug_mask: bool,
        out: *const *mut c_void,
        max_lengths: *mut i64,
    ) -> *const c_char;
    fn trainkit_sdpa_efficient_backward(
        input: &RawInputs,
        options: &RawSdpaOptions,
        saved: &RawEfficientBackward,
        out: *const *mut c_void,
    ) -> *const c_char;
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        bail!(
            "LibTorch attention: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

fn tensor_ptr(tensor: Option<&Tensor>) -> *const c_void {
    tensor.map_or(ptr::null(), |tensor| tensor.as_ptr().cast())
}

fn outputs<const N: usize>(
    run: impl FnOnce(*const *mut c_void) -> *const c_char,
) -> Result<[Tensor; N]> {
    let mut tensors = std::array::from_fn(|_| Tensor::new());
    let pointers: [_; N] = std::array::from_fn(|i| tensors[i].as_mut_ptr().cast());
    check(run(pointers.as_ptr()))?;
    Ok(tensors)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SdpaOptions<'a> {
    pub mask: Option<&'a Tensor>,
    pub dropout_p: f64,
    pub causal: bool,
    pub scale: Option<f64>,
    pub enable_gqa: bool,
}

impl SdpaOptions<'_> {
    fn raw(self) -> RawSdpaOptions {
        RawSdpaOptions {
            mask: tensor_ptr(self.mask),
            dropout_p: self.dropout_p,
            scale: self.scale.unwrap_or_default(),
            has_scale: self.scale.is_some(),
            causal: self.causal,
            enable_gqa: self.enable_gqa,
        }
    }
}

/// Runs ATen SDPA with automatic backend selection and autograd support.
/// The given dropout probability applies even during inference.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
) -> Result<Tensor> {
    let mut out = Tensor::new();
    check(unsafe {
        trainkit_sdpa(
            &RawInputs::new(query, key, value),
            &options.raw(),
            out.as_mut_ptr().cast(),
        )
    })?;
    Ok(out)
}

/// Queries the backend selected by ATen for these inputs and settings.
pub fn sdpa_backend(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
) -> Result<SdpBackend> {
    let mut backend = -1;
    check(unsafe {
        trainkit_sdpa_backend(
            &RawInputs::new(query, key, value),
            &options.raw(),
            &mut backend,
        )
    })?;
    match backend {
        0 => Ok(SdpBackend::Math),
        1 => Ok(SdpBackend::FlashAttention),
        2 => Ok(SdpBackend::EfficientAttention),
        3 => Ok(SdpBackend::CudnnAttention),
        4 => Ok(SdpBackend::Overrideable),
        _ => bail!("ATen did not select a known SDPA backend (code {backend})"),
    }
}

/// Calls the ATen math implementation directly. Returns output and attention weights.
pub fn scaled_dot_product_attention_math(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
) -> Result<(Tensor, Tensor)> {
    let [out, weights] = outputs(|out| unsafe {
        trainkit_sdpa_math(&RawInputs::new(query, key, value), &options.raw(), out)
    })?;
    Ok((out, weights))
}

/// Calls CPU FlashAttention directly. Returns output and log-sum-exp.
pub fn scaled_dot_product_flash_attention_cpu(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
) -> Result<(Tensor, Tensor)> {
    let [out, logsumexp] = outputs(|out| unsafe {
        trainkit_sdpa_flash_cpu(&RawInputs::new(query, key, value), &options.raw(), out)
    })?;
    Ok((out, logsumexp))
}

/// Auxiliary outputs shared by the fused Flash and cuDNN SDPA operators.
/// An unused ATen output slot is returned as an undefined tensor.
#[derive(Debug)]
pub struct FusedSdpaOutput {
    pub output: Tensor,
    pub logsumexp: Tensor,
    pub cu_seqlens_q: Tensor,
    pub cu_seqlens_k: Tensor,
    pub max_seqlen_q: i64,
    pub max_seqlen_k: i64,
    /// Flash RNG state or cuDNN Philox seed.
    pub rng_state: Tensor,
    /// cuDNN Philox offset. The Flash schema reserves this slot.
    pub philox_offset: Tensor,
    pub debug_mask: Tensor,
}

fn fused_sdpa_outputs(
    run: impl FnOnce(*const *mut c_void, *mut i64) -> *const c_char,
) -> Result<FusedSdpaOutput> {
    let mut lengths = [0; 2];
    let [
        output,
        logsumexp,
        cu_seqlens_q,
        cu_seqlens_k,
        rng_state,
        philox_offset,
        debug_mask,
    ] = outputs(|out| run(out, lengths.as_mut_ptr()))?;
    Ok(FusedSdpaOutput {
        output,
        logsumexp,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q: lengths[0],
        max_seqlen_k: lengths[1],
        rng_state,
        philox_offset,
        debug_mask,
    })
}

fn cuda_inputs(query: &Tensor, key: &Tensor, value: &Tensor) -> Result<RawInputs> {
    ensure!(
        query.defined() && key.defined() && value.defined(),
        "attention inputs must be defined"
    );
    let device = query.device();
    ensure!(
        matches!(device, Device::Cuda(_)) && key.device() == device && value.device() == device,
        "CUDA attention requires Q/K/V on the same CUDA device"
    );
    Ok(RawInputs::new(query, key, value))
}

fn flash_sdpa_options(options: SdpaOptions<'_>) -> Result<RawSdpaOptions> {
    ensure!(
        options.mask.is_none(),
        "CUDA Flash SDPA accepts causal masking only"
    );
    ensure!(
        !options.enable_gqa,
        "direct Flash SDPA infers grouped heads from Q/K/V"
    );
    Ok(options.raw())
}

/// Direct CUDA Flash SDPA for BHSD Q/K/V. Returns auxiliary backward outputs.
pub fn scaled_dot_product_flash_attention_cuda(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
    return_debug_mask: bool,
) -> Result<FusedSdpaOutput> {
    let input = cuda_inputs(query, key, value)?;
    let options = flash_sdpa_options(options)?;
    fused_sdpa_outputs(|out, lengths| unsafe {
        trainkit_sdpa_flash_cuda(
            &input,
            &options,
            ptr::null(),
            return_debug_mask,
            out,
            lengths,
        )
    })
}

/// Optional Q/K/V descale tensors for the quantized Flash overloads.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlashDescales<'a> {
    pub query: Option<&'a Tensor>,
    pub key: Option<&'a Tensor>,
    pub value: Option<&'a Tensor>,
}

impl FlashDescales<'_> {
    fn raw(self) -> RawInputs {
        RawInputs {
            query: tensor_ptr(self.query),
            key: tensor_ptr(self.key),
            value: tensor_ptr(self.value),
        }
    }
}

/// Direct quantized Flash SDPA for BHSD Q/K/V. Requires a compatible
/// quantized Flash implementation registered with LibTorch, such as FA3.
///
/// # Safety
///
/// Descale tensors must satisfy the registered kernel's shape, dtype,
/// device and lifetime requirements.
pub unsafe fn scaled_dot_product_flash_attention_quantized(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    descales: FlashDescales<'_>,
    options: SdpaOptions<'_>,
    return_debug_mask: bool,
) -> Result<FusedSdpaOutput> {
    let input = cuda_inputs(query, key, value)?;
    let options = flash_sdpa_options(options)?;
    fused_sdpa_outputs(|out, lengths| unsafe {
        trainkit_sdpa_flash_cuda(
            &input,
            &options,
            &descales.raw(),
            return_debug_mask,
            out,
            lengths,
        )
    })
}

/// Direct cuDNN SDPA for BHSD Q/K/V. Pass the optional additive attention bias
/// in `options.mask`. Set `compute_logsumexp` when backward will follow.
pub fn scaled_dot_product_cudnn_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
    compute_logsumexp: bool,
    return_debug_mask: bool,
) -> Result<FusedSdpaOutput> {
    let input = cuda_inputs(query, key, value)?;
    ensure!(
        !options.enable_gqa,
        "direct cuDNN SDPA infers grouped heads from Q/K/V"
    );
    if let Some(bias) = options.mask {
        ensure!(
            bias.defined() && bias.device() == query.device(),
            "cuDNN bias must be on the Q/K/V device"
        );
        ensure!(
            bias.f_is_floating_point()?,
            "cuDNN requires an additive floating-point bias"
        );
    }
    fused_sdpa_outputs(|out, lengths| unsafe {
        trainkit_sdpa_cudnn(
            &input,
            &options.raw(),
            compute_logsumexp,
            return_debug_mask,
            out,
            lengths,
        )
    })
}

#[derive(Debug)]
pub struct EfficientAttentionOutput {
    pub output: Tensor,
    pub logsumexp: Tensor,
    pub philox_seed: Tensor,
    pub philox_offset: Tensor,
}

/// Direct efficient SDPA with log-sum-exp enabled for explicit backward.
/// `options.mask` is an additive attention bias.
pub fn scaled_dot_product_efficient_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
) -> Result<EfficientAttentionOutput> {
    cuda_inputs(query, key, value)?;
    ensure!(
        !options.enable_gqa,
        "efficient SDPA does not support enable_gqa"
    );
    let (output, logsumexp, philox_seed, philox_offset) =
        Tensor::f_internal_scaled_dot_product_efficient_attention(
            query,
            key,
            value,
            options.mask,
            true,
            options.dropout_p,
            options.causal,
            options.scale,
        )?;
    Ok(EfficientAttentionOutput {
        output,
        logsumexp,
        philox_seed,
        philox_offset,
    })
}

/// Runs direct efficient SDPA backward. The mask and returned array use
/// Q, K, V, bias order. An unused native gradient can be undefined.
///
/// # Safety
///
/// `saved` must come from the matching forward call with the same unchanged
/// Q/K/V, bias, dropout, causal flag and scale, and its tensors must stay valid
/// through execution. Request a bias gradient only when forward used a bias.
pub unsafe fn scaled_dot_product_efficient_attention_backward(
    grad_output: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: SdpaOptions<'_>,
    saved: &EfficientAttentionOutput,
    grad_input_mask: [bool; 4],
) -> Result<[Tensor; 4]> {
    let input = cuda_inputs(query, key, value)?;
    ensure!(
        !options.enable_gqa,
        "efficient SDPA does not support enable_gqa"
    );
    ensure!(
        !grad_input_mask[3] || options.mask.is_some(),
        "bias gradient requires an attention bias"
    );
    ensure!(
        grad_output.defined()
            && grad_output.device() == query.device()
            && grad_output.size() == saved.output.size(),
        "upstream gradient must match the efficient attention output"
    );
    let saved = RawEfficientBackward {
        grad_output: tensor_ptr(Some(grad_output)),
        output: tensor_ptr(Some(&saved.output)),
        logsumexp: tensor_ptr(Some(&saved.logsumexp)),
        philox_seed: tensor_ptr(Some(&saved.philox_seed)),
        philox_offset: tensor_ptr(Some(&saved.philox_offset)),
        grad_input_mask,
    };
    outputs(|out| unsafe { trainkit_sdpa_efficient_backward(&input, &options.raw(), &saved, out) })
}

/// Options for the low-level CUDA FlashAttention forward operator.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlashAttentionOptions<'a> {
    pub cu_seqlens_q: Option<&'a Tensor>,
    pub cu_seqlens_k: Option<&'a Tensor>,
    pub seqused_k: Option<&'a Tensor>,
    pub alibi_slopes: Option<&'a Tensor>,
    pub block_table: Option<&'a Tensor>,
    pub max_seqlen_q: i64,
    pub max_seqlen_k: i64,
    pub window_left: Option<i64>,
    pub window_right: Option<i64>,
    pub num_splits: Option<i64>,
    pub dropout_p: f64,
    pub scale: Option<f64>,
    pub causal: bool,
    pub return_debug_mask: bool,
}

#[derive(Debug)]
pub struct FlashAttentionOutput {
    pub output: Tensor,
    pub logsumexp: Tensor,
    pub rng_state: Tensor,
    /// Compatibility slot in the ATen tuple.
    pub unused: Tensor,
    pub debug_mask: Tensor,
}

/// Calls ATen `_flash_attention_forward` with dense BSHD or packed THD inputs.
/// Use `scaled_dot_product_attention` for automatic dispatch and autograd.
///
/// # Safety
///
/// The caller must supply valid kernel metadata on the correct CUDA device.
/// Packed cumulative lengths must start at zero, end at the corresponding
/// token count, be monotonic, and agree with the batch and maximum lengths.
/// Used lengths and page indices must stay within the corresponding sequence
/// or KV storage. Keep metadata storage valid and immutable through execution.
pub unsafe fn flash_attention_forward(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: FlashAttentionOptions<'_>,
) -> Result<FlashAttentionOutput> {
    flash_attention_forward_impl(query, key, value, options, None)
}

/// Quantized overload of the low-level CUDA FlashAttention forward operator.
/// Requires a compatible implementation registered with LibTorch, such as FA3.
///
/// # Safety
///
/// The metadata requirements of [flash_attention_forward] apply. Descale
/// tensors must also satisfy the registered kernel's requirements.
pub unsafe fn flash_attention_forward_quantized(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: FlashAttentionOptions<'_>,
    descales: FlashDescales<'_>,
) -> Result<FlashAttentionOutput> {
    ensure!(
        options.block_table.is_none() && options.num_splits.is_none(),
        "quantized FlashAttention does not accept a block table or split count"
    );
    flash_attention_forward_impl(query, key, value, options, Some(descales))
}

// Low-level metadata must be validated by the calling API's user.
fn flash_attention_forward_impl(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: FlashAttentionOptions<'_>,
    descales: Option<FlashDescales<'_>>,
) -> Result<FlashAttentionOutput> {
    ensure!(
        options.cu_seqlens_q.is_some() == options.cu_seqlens_k.is_some(),
        "FlashAttention requires both cumulative sequence length tensors for packed inputs"
    );
    for length in [
        options.window_left,
        options.window_right,
        options.num_splits,
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            length >= 0,
            "negative FlashAttention window size or split count"
        );
    }
    let raw = RawFlashOptions {
        cu_seqlens_q: tensor_ptr(options.cu_seqlens_q),
        cu_seqlens_k: tensor_ptr(options.cu_seqlens_k),
        seqused_k: tensor_ptr(options.seqused_k),
        alibi_slopes: tensor_ptr(options.alibi_slopes),
        block_table: tensor_ptr(options.block_table),
        max_q: options.max_seqlen_q,
        max_k: options.max_seqlen_k,
        window_left: options.window_left.unwrap_or(-1),
        window_right: options.window_right.unwrap_or(-1),
        num_splits: options.num_splits.unwrap_or(-1),
        dropout_p: options.dropout_p,
        scale: options.scale.unwrap_or_default(),
        has_scale: options.scale.is_some(),
        causal: options.causal,
        return_debug_mask: options.return_debug_mask,
    };
    let input = cuda_inputs(query, key, value)?;
    let descales = descales.map(FlashDescales::raw);
    let descales = descales.as_ref().map_or(ptr::null(), std::ptr::from_ref);
    let [output, logsumexp, rng_state, unused, debug_mask] = outputs(|out| unsafe {
        trainkit_native_flash_attention_forward(&input, &raw, descales, out)
    })?;
    Ok(FlashAttentionOutput {
        output,
        logsumexp,
        rng_state,
        unused,
        debug_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Cuda, Device, Kind};

    #[test]
    fn native_sdpa_matches_tch_and_preserves_autograd() -> Result<()> {
        let input =
            Tensor::f_randn([1, 2, 4, 16], (Kind::Float, Device::Cpu))?.set_requires_grad(true);
        let options = SdpaOptions {
            causal: true,
            scale: Some(0.2),
            ..Default::default()
        };
        let result = scaled_dot_product_attention(&input, &input, &input, options)?;
        let expected = Tensor::f_scaled_dot_product_attention::<&Tensor>(
            &input,
            &input,
            &input,
            None,
            0.0,
            true,
            Some(0.2),
            false,
        )?;
        assert!(result.f_equal(&expected)?);
        assert!(matches!(
            sdpa_backend(&input, &input, &input, options)?,
            SdpBackend::Math | SdpBackend::FlashAttention
        ));
        let (math, weights) = scaled_dot_product_attention_math(&input, &input, &input, options)?;
        assert_eq!(weights.size(), [1, 2, 4, 4]);
        assert!(math.f_allclose(&result, 1e-5, 1e-6, false)?);
        let (flash, lse) = scaled_dot_product_flash_attention_cpu(&input, &input, &input, options)?;
        assert_eq!(lse.size(), [1, 2, 4]);
        assert!(flash.f_allclose(&math, 1e-5, 1e-6, false)?);
        result.f_sum(Kind::Float)?.f_backward()?;
        assert!(input.f_grad()?.defined());
        Ok(())
    }

    #[test]
    fn direct_cuda_sdpa_matches_math_and_efficient_backward_matches_autograd() -> Result<()> {
        if !Cuda::is_available() {
            return Ok(());
        }
        let device = Device::Cuda(0);
        let make_input = || -> Result<Tensor> {
            Ok(Tensor::f_randn([1, 2, 32, 64], (Kind::Half, device))?.set_requires_grad(true))
        };
        let query = make_input()?;
        let key = make_input()?;
        let value = make_input()?;
        let options = SdpaOptions {
            causal: true,
            scale: Some(0.2),
            ..Default::default()
        };
        let (math, _) = scaled_dot_product_attention_math(&query, &key, &value, options)?;
        let flash = scaled_dot_product_flash_attention_cuda(&query, &key, &value, options, false)?;
        assert_eq!(flash.max_seqlen_q, 32);
        assert_eq!(flash.max_seqlen_k, 32);
        assert!(flash.logsumexp.defined());
        assert!(flash.output.f_allclose(&math, 5e-3, 5e-3, false)?);

        if Cuda::cudnn_is_available() {
            let cudnn =
                scaled_dot_product_cudnn_attention(&query, &key, &value, options, true, false)?;
            assert!(cudnn.logsumexp.defined());
            assert!(cudnn.output.f_allclose(&math, 5e-3, 5e-3, false)?);
        }

        let saved = scaled_dot_product_efficient_attention(&query, &key, &value, options)?;
        assert!(saved.output.f_allclose(&math, 5e-3, 5e-3, false)?);
        let upstream = saved.output.f_randn_like()?;
        let expected = crate::torch::autograd::grad(
            &[&math],
            &[&query, &key, &value],
            &[Some(&upstream)],
            Default::default(),
        )?;
        // SAFETY: saved is from the matching efficient forward, with no bias.
        let actual = unsafe {
            scaled_dot_product_efficient_attention_backward(
                &upstream,
                &query,
                &key,
                &value,
                options,
                &saved,
                [true, true, true, false],
            )?
        };
        for (actual, expected) in actual.iter().zip(expected) {
            assert!(actual.f_allclose(&expected.unwrap(), 1e-2, 1e-2, false)?);
        }
        assert!(!actual[3].defined());
        Ok(())
    }

    #[test]
    fn native_packed_flash_matches_dense_sdpa() -> Result<()> {
        if !Cuda::is_available() {
            return Ok(());
        }
        let device = Device::Cuda(0);
        let input = Tensor::f_randn([7, 2, 32], (Kind::Half, device))?;
        let lengths = Tensor::f_from_slice(&[0i32, 3, 7])?.f_to_device(device)?;
        // SAFETY: both inputs use the same two packed sequences of lengths 3 and 4.
        let flash = unsafe {
            flash_attention_forward(
                &input,
                &input,
                &input,
                FlashAttentionOptions {
                    cu_seqlens_q: Some(&lengths),
                    cu_seqlens_k: Some(&lengths),
                    max_seqlen_q: 4,
                    max_seqlen_k: 4,
                    causal: true,
                    ..Default::default()
                },
            )?
        };
        assert_eq!(flash.output.size(), input.size());
        for (start, len) in [(0, 3), (3, 4)] {
            let dense = input
                .f_narrow(0, start, len)?
                .f_transpose(0, 1)?
                .f_unsqueeze(0)?;
            let expected = scaled_dot_product_attention(
                &dense,
                &dense,
                &dense,
                SdpaOptions {
                    causal: true,
                    ..Default::default()
                },
            )?
            .f_squeeze_dim(0)?
            .f_transpose(0, 1)?;
            assert!(
                flash
                    .output
                    .f_narrow(0, start, len)?
                    .f_allclose(&expected, 5e-3, 5e-3, false)?
            );
        }
        Ok(())
    }
}
