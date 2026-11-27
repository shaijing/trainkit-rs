//! Attention operators provided by LibTorch.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail, ensure};
use tch::Tensor;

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
    let [output, logsumexp, rng_state, unused, debug_mask] = outputs(|out| unsafe {
        trainkit_native_flash_attention_forward(&RawInputs::new(query, key, value), &raw, out)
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
