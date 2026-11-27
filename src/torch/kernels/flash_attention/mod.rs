//! Autograd-enabled CUDA Oxide attention for PyTorch tensors.

mod auxiliary;
mod cache;
pub use auxiliary::{
    PreparedAttention, SequenceTensorMetadata, flash_attn_combine, flash_attn_with_tensor_metadata,
    get_scheduler_metadata,
};
pub use cache::{CacheAppendTensors, TensorRotary, flash_attn_with_kvcache};

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail, ensure};
use cuda_core::{
    CudaContext, CudaStream, DeviceAllocation, DeviceBuffer, DeviceCopy, RawDeviceBuffer,
};
use tch::{Device, Kind, Tensor};

use crate::kernels::flash_attention::backward::LowpFlashAttentionBackward;
use crate::kernels::flash_attention::lowp::{
    LowpConfig, LowpDType, LowpFlashAttention, LowpPlan, SequenceMetadata, StridedLayouts,
    tensor_span,
};
use crate::kernels::flash_attention::schedule::ScheduleOptions;

#[derive(Clone, Copy, Debug, Default)]
pub struct FlashAttentionOptions {
    pub max_query_len: Option<usize>,
    pub max_key_len: Option<usize>,
    pub window_left: Option<usize>,
    pub window_right: Option<usize>,
    pub attention_chunk: usize,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
    pub causal: bool,
    pub deterministic: bool,
    pub schedule: ScheduleOptions,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IntSlice {
    data: *const i32,
    size: usize,
}

impl IntSlice {
    fn new(values: Option<&[i32]>) -> Self {
        values.map_or(
            Self {
                data: ptr::null(),
                size: 0,
            },
            |values| Self {
                data: values.as_ptr(),
                size: values.len(),
            },
        )
    }

    /// The original Rust caller keeps this slice alive throughout the bridge call.
    unsafe fn as_slice(&self) -> Option<&[i32]> {
        (!self.data.is_null()).then(|| unsafe { std::slice::from_raw_parts(self.data, self.size) })
    }
}

#[repr(C)]
struct Options {
    max_query_len: i64,
    max_key_len: i64,
    window_left: i64,
    window_right: i64,
    chunk: i64,
    scale: f32,
    softcap: f32,
    splits: u32,
    sm_margin: u32,
    has_scale: bool,
    causal: bool,
    deterministic: bool,
    cu_seqlens_q: IntSlice,
    cu_seqlens_k: IntSlice,
    seqused_q: IntSlice,
    seqused_k: IntSlice,
    leftpad_k: IntSlice,
}

unsafe extern "C" {
    fn trainkit_flash_autograd(
        query: *const c_void,
        key: *const c_void,
        value: *const c_void,
        options: *const Options,
        output: *mut c_void,
        lse: *mut c_void,
    ) -> *const c_char;
    fn trainkit_flash_current_stream(device: i32, stream: *mut *mut c_void) -> *const c_char;
    fn trainkit_flash_cuda_guard(device: i32, guard: *mut *mut c_void) -> *const c_char;
    fn trainkit_flash_cuda_unguard(guard: *mut c_void);
    fn trainkit_flash_bump_versions(key: *const c_void, value: *const c_void) -> *const c_char;
}

struct DeviceModules {
    context: Arc<CudaContext>,
    forward: LowpFlashAttention,
    backward: RefCell<Option<Arc<LowpFlashAttentionBackward>>>,
    dense_plan: RefCell<Option<DensePlan>>,
}

struct DensePlan {
    config: LowpConfig,
    layouts: StridedLayouts,
    stream: usize,
    schedule: ScheduleOptions,
    plan: Arc<LowpPlan>,
}

impl DeviceModules {
    fn backward(&self) -> Result<Arc<LowpFlashAttentionBackward>> {
        let mut cached = self.backward.borrow_mut();
        if let Some(module) = cached.as_ref() {
            return Ok(module.clone());
        }
        let module = Arc::new(LowpFlashAttentionBackward::load(&self.context)?);
        *cached = Some(module.clone());
        Ok(module)
    }

    fn plan(
        &self,
        stream: &CudaStream,
        config: LowpConfig,
        layouts: StridedLayouts,
        metadata: SequenceMetadata<'_>,
        schedule: ScheduleOptions,
    ) -> Result<Arc<LowpPlan>> {
        if metadata != SequenceMetadata::default() {
            return Ok(Arc::new(self.forward.prepare_with_schedule(
                stream, config, layouts, metadata, schedule,
            )?));
        }
        let handle = stream.cu_stream() as usize;
        let mut cached = self.dense_plan.borrow_mut();
        if let Some(cached) = cached.as_ref() {
            if (cached.config, cached.layouts, cached.stream) == (config, layouts, handle)
                && (cached.schedule.num_splits, cached.schedule.sm_margin)
                    == (schedule.num_splits, schedule.sm_margin)
            {
                return Ok(cached.plan.clone());
            }
        }
        let plan = Arc::new(
            self.forward
                .prepare_with_schedule(stream, config, layouts, metadata, schedule)?,
        );
        *cached = Some(DensePlan {
            config,
            layouts,
            stream: handle,
            schedule,
            plan: plan.clone(),
        });
        Ok(plan)
    }
}

struct SavedPlan {
    context: Arc<CudaContext>,
    backward: Arc<LowpFlashAttentionBackward>,
    plan: Arc<LowpPlan>,
    deterministic: bool,
}

thread_local! {
    static MODULES: RefCell<HashMap<usize, DeviceModules>> = RefCell::new(HashMap::new());
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn with_modules<R>(device: usize, f: impl FnOnce(&DeviceModules) -> Result<R>) -> Result<R> {
    MODULES.with_borrow_mut(|modules| {
        if let std::collections::hash_map::Entry::Vacant(entry) = modules.entry(device) {
            let context = CudaContext::new(device)?;
            let forward = LowpFlashAttention::load(&context)?;
            entry.insert(DeviceModules {
                context,
                forward,
                backward: RefCell::default(),
                dense_plan: RefCell::default(),
            });
        }
        f(&modules[&device])
    })
}

fn with_current_cuda<R>(
    device: usize,
    f: impl FnOnce(&DeviceModules, &Arc<CudaStream>) -> Result<R>,
) -> Result<R> {
    struct DeviceGuard(*mut c_void);
    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            // SAFETY: This is the owned c10 guard returned by the bridge.
            unsafe { trainkit_flash_cuda_unguard(self.0) };
        }
    }
    let ordinal = i32::try_from(device)?;
    let mut guard = ptr::null_mut();
    // SAFETY: The bridge initializes the out pointer or returns an error.
    checked_error(unsafe { trainkit_flash_cuda_guard(ordinal, &mut guard) })?;
    let _guard = DeviceGuard(guard);
    let mut stream = ptr::null_mut();
    checked_error(unsafe { trainkit_flash_current_stream(ordinal, &mut stream) })?;
    with_modules(device, |modules| {
        // SAFETY: c10 guards the device owning its current stream.
        let stream = unsafe { CudaStream::borrow_raw(stream, &modules.context) };
        f(modules, &stream)
    })
}

fn bump_versions(key: &Tensor, value: &Tensor) -> Result<()> {
    // SAFETY: Both Tensor handles are live for the duration of the call.
    checked_error(unsafe {
        trainkit_flash_bump_versions(key.as_ptr().cast(), value.as_ptr().cast())
    })
}

/// Independent BSHD Q/K/V, or THD for a tensor with cumulative sequence offsets.
/// Returns O and FP32 LSE on PyTorch's current CUDA stream. Autograd saves
/// Q, K, V, O and LSE and uses Oxide backward for first derivatives.
pub fn flash_attn(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: FlashAttentionOptions,
    metadata: SequenceMetadata<'_>,
) -> Result<(Tensor, Tensor)> {
    fn optional(value: Option<usize>) -> Result<i64> {
        value.map_or(Ok(-1), |v| {
            i64::try_from(v).context("attention option exceeds int64")
        })
    }
    let options = Options {
        max_query_len: optional(options.max_query_len)?,
        max_key_len: optional(options.max_key_len)?,
        window_left: optional(options.window_left)?,
        window_right: optional(options.window_right)?,
        chunk: i64::try_from(options.attention_chunk)?,
        scale: options.scale.unwrap_or_default(),
        softcap: options.softcap.unwrap_or_default(),
        splits: options.schedule.num_splits.unwrap_or(0),
        sm_margin: options.schedule.sm_margin,
        has_scale: options.scale.is_some(),
        causal: options.causal,
        deterministic: options.deterministic,
        cu_seqlens_q: IntSlice::new(metadata.cu_seqlens_q),
        cu_seqlens_k: IntSlice::new(metadata.cu_seqlens_k),
        seqused_q: IntSlice::new(metadata.seqused_q),
        seqused_k: IntSlice::new(metadata.seqused_k),
        leftpad_k: IntSlice::new(metadata.leftpad_k),
    };
    let mut output = Tensor::new();
    let mut lse = Tensor::new();
    // SAFETY: All C++ Tensor handles and the borrowed option slices remain
    // live during this synchronous call. The bridge stores owned descriptors.
    checked_error(unsafe {
        trainkit_flash_autograd(
            query.as_ptr().cast(),
            key.as_ptr().cast(),
            value.as_ptr().cast(),
            &options,
            output.as_mut_ptr().cast(),
            lse.as_mut_ptr().cast(),
        )
    })?;
    Ok((output, lse))
}

/// Packed [B,S,3,H,D] or [T,3,H,D] QKV. Autograd tracks the split views.
pub fn flash_attn_qkv_packed(
    qkv: &Tensor,
    options: FlashAttentionOptions,
    metadata: SequenceMetadata<'_>,
) -> Result<(Tensor, Tensor)> {
    let shape = qkv.size();
    ensure!(
        matches!(shape.as_slice(), [_, _, 3, _, _] | [_, 3, _, _]),
        "invalid packed QKV shape"
    );
    let axis = shape.len() as i64 - 3;
    flash_attn(
        &qkv.f_select(axis, 0)?,
        &qkv.f_select(axis, 1)?,
        &qkv.f_select(axis, 2)?,
        options,
        metadata,
    )
}

struct TensorAllocation {
    _owner: Mutex<Tensor>,
    context: Arc<CudaContext>,
    pointer: u64,
    bytes: usize,
}

// SAFETY: The retained Tensor keeps its CUDA storage alive. The adapter wraps
// only verified spans and all accesses are ordered by the current PyTorch stream.
unsafe impl DeviceAllocation for TensorAllocation {
    fn device_ptr(&self) -> u64 {
        self.pointer
    }
    fn len_bytes(&self) -> usize {
        self.bytes
    }
    fn context(&self) -> Arc<CudaContext> {
        self.context.clone()
    }
}

fn wrap<T: DeviceCopy>(
    tensor: &Tensor,
    context: &Arc<CudaContext>,
    elements: usize,
    kind: Kind,
) -> Result<DeviceBuffer<T>> {
    ensure!(
        tensor.device() == Device::Cuda(context.ordinal()) && tensor.kind() == kind,
        "tensor must have the expected dtype and CUDA device"
    );
    let bytes = elements
        .checked_mul(size_of::<T>())
        .context("tensor span exceeds usize")?;
    let pointer = if bytes == 0 {
        0
    } else {
        tensor.data_ptr() as u64
    };
    ensure!(bytes == 0 || pointer != 0, "undefined tensor storage");
    let owner = Arc::new(TensorAllocation {
        _owner: Mutex::new(tensor.shallow_clone()),
        context: context.clone(),
        pointer,
        bytes,
    });
    // SAFETY: PyTorch validates that the view fits its storage. Callers pass
    // its strided span (or a smaller view) and retain it via the foreign owner.
    Ok(unsafe {
        DeviceBuffer::from_storage_copy(RawDeviceBuffer::foreign(owner, bytes), elements)?
    })
}

fn shape_and_strides(tensor: &Tensor) -> Result<([usize; 4], [usize; 3])> {
    let shape = tensor
        .size()
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let stride = tensor
        .stride()
        .into_iter()
        .map(usize::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    match (shape.as_slice(), stride.as_slice()) {
        (&[b, s, h, d], &[sb, ss, sh, 1]) => Ok(([b, s, h, d], [sb, ss, sh])),
        (&[t, h, d], &[st, sh, 1]) => Ok(([1, t, h, d], [0, st, sh])),
        _ => bail!("attention tensors must be BSHD or THD with unit last stride"),
    }
}

fn checked_error(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // SAFETY: Both bridge implementations return a thread-local C string.
        bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    }
    Ok(())
}

fn ffi(f: impl FnOnce() -> Result<()>) -> *const c_char {
    let message = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return ptr::null(),
        Ok(Err(error)) => format!("{error:#}"),
        Err(_) => "unexpected panic in CUDA Oxide attention".into(),
    };
    LAST_ERROR.with_borrow_mut(|error| {
        *error = CString::new(message.replace('\0', " ")).expect("removed nul characters");
        error.as_ptr()
    })
}

/// C++ supplies a live pointer to an at::Tensor. The clone takes a reference
/// to the underlying TensorImpl that can be retained through CUDA completion.
unsafe fn clone_tensor(handle: *const c_void) -> Tensor {
    unsafe { Tensor::clone_from_ptr(handle.cast_mut().cast()) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn trainkit_flash_forward_impl(
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    o: *const c_void,
    lse: *const c_void,
    options: *const Options,
    stream: *mut c_void,
    save: bool,
    state: *mut *mut c_void,
) -> *const c_char {
    ffi(|| {
        // SAFETY: The C++ bridge passes live tensor handles and a stack options struct.
        let [q, k, v, o, lse] = [q, k, v, o, lse].map(|handle| unsafe { clone_tensor(handle) });
        let options = unsafe { &*options };
        let metadata = unsafe {
            SequenceMetadata {
                cu_seqlens_q: options.cu_seqlens_q.as_slice(),
                cu_seqlens_k: options.cu_seqlens_k.as_slice(),
                seqused_q: options.seqused_q.as_slice(),
                seqused_k: options.seqused_k.as_slice(),
                leftpad_k: options.leftpad_k.as_slice(),
            }
        };
        let Device::Cuda(device) = q.device() else {
            bail!("FlashAttention requires CUDA")
        };
        let kind = q.kind();
        let dtype = match kind {
            Kind::Half => LowpDType::F16,
            Kind::BFloat16 => LowpDType::BF16,
            _ => bail!("FlashAttention requires FP16 or BF16"),
        };
        let (q_shape, q_stride) = shape_and_strides(&q)?;
        let (k_shape, k_stride) = shape_and_strides(&k)?;
        let (v_shape, v_stride) = shape_and_strides(&v)?;
        let (o_shape, o_stride) = shape_and_strides(&o)?;
        let [q_batches, q_extent, heads, dim] = q_shape;
        let [k_batches, k_extent, kv_heads, k_dim] = k_shape;
        ensure!(
            q_shape == o_shape && k_shape == v_shape && dim == k_dim && k.dim() == v.dim(),
            "invalid Q/K/V/O shapes"
        );
        ensure!(
            q.dim()
                == if metadata.cu_seqlens_q.is_some() {
                    3
                } else {
                    4
                }
                && k.dim()
                    == if metadata.cu_seqlens_k.is_some() {
                        3
                    } else {
                        4
                    },
            "packed tensors require cumulative sequence offsets"
        );
        let batch_size = match metadata.cu_seqlens_q {
            Some(offsets) => offsets.len().checked_sub(1).context("empty Q offsets")?,
            None => q_batches,
        };
        let validate_extent = |offsets: Option<&[i32]>, batches, extent, max_len: i64| {
            if let Some(offsets) = offsets {
                ensure!(
                    offsets
                        .last()
                        .copied()
                        .and_then(|n| usize::try_from(n).ok())
                        == Some(extent),
                    "last cumulative offset must equal the packed tensor extent"
                );
                ensure!(
                    max_len >= 0,
                    "packed attention requires an explicit maximum sequence length"
                );
                Ok(usize::try_from(max_len)?)
            } else {
                ensure!(batches == batch_size, "Q/K/V batch counts differ");
                ensure!(
                    max_len < 0 || usize::try_from(max_len)? == extent,
                    "dense maximum sequence length must equal the tensor extent"
                );
                Ok(extent)
            }
        };
        let max_query_len = validate_extent(
            metadata.cu_seqlens_q,
            q_batches,
            q_extent,
            options.max_query_len,
        )?;
        let max_key_len = validate_extent(
            metadata.cu_seqlens_k,
            k_batches,
            k_extent,
            options.max_key_len,
        )?;
        let attention_chunk = usize::try_from(options.chunk)?;
        ensure!(
            !save || attention_chunk == 0,
            "attention_chunk is forward-only"
        );
        ensure!(
            !save || !options.deterministic || dim <= 192,
            "deterministic backward requires head_dim <= 192"
        );
        let config = LowpConfig {
            batch_size,
            max_query_len,
            max_key_len,
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim: dim,
            dtype,
            causal: options.causal,
            scale: options.has_scale.then_some(options.scale),
            softcap: Some(options.softcap),
            window_left: usize::try_from(options.window_left).ok(),
            window_right: usize::try_from(options.window_right).ok(),
            attention_chunk,
        };
        let layouts = StridedLayouts {
            query: q_stride,
            key: k_stride,
            value: v_stride,
            output: o_stride,
        };
        with_modules(device, |modules| {
            let ctx = &modules.context;
            // SAFETY: PyTorch selected this stream for the guarded CUDA device.
            let stream = unsafe { CudaStream::borrow_raw(stream, ctx) };
            let q = wrap::<u16>(&q, ctx, tensor_span(q_shape, q_stride, false)?, kind)?;
            let k = wrap::<u16>(&k, ctx, tensor_span(k_shape, k_stride, false)?, kind)?;
            let v = wrap::<u16>(&v, ctx, tensor_span(k_shape, v_stride, false)?, kind)?;
            let mut o = wrap::<u16>(&o, ctx, tensor_span(o_shape, o_stride, true)?, kind)?;
            let mut lse = wrap::<f32>(&lse, ctx, lse.numel(), Kind::Float)?;
            let plan = modules.plan(
                &stream,
                config,
                layouts,
                metadata,
                ScheduleOptions {
                    num_splits: Some(options.splits),
                    sm_margin: options.sm_margin,
                },
            )?;
            let backward = save.then(|| modules.backward()).transpose()?;
            modules
                .forward
                .forward(&stream, &plan, &q, &k, &v, &mut o, &mut lse)?;
            if let Some(backward) = backward {
                let saved = Box::new(SavedPlan {
                    context: ctx.clone(),
                    backward,
                    plan,
                    deterministic: options.deterministic,
                });
                // SAFETY: C++ owns the returned Box and drops it from SavedPlan.
                unsafe { *state = Box::into_raw(saved).cast() };
            }
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn trainkit_flash_backward_impl(
    state: *const c_void,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    o: *const c_void,
    dout: *const c_void,
    lse: *const c_void,
    dq: *const c_void,
    dk: *const c_void,
    dv: *const c_void,
    stream: *mut c_void,
) -> *const c_char {
    ffi(|| {
        // SAFETY: The autograd node owns the saved plan and tensor arguments.
        let saved = unsafe { &*state.cast::<SavedPlan>() };
        let [q, k, v, o, dout, lse, dq, dk, dv] =
            [q, k, v, o, dout, lse, dq, dk, dv].map(|handle| unsafe { clone_tensor(handle) });
        let kind = q.kind();
        let ctx = &saved.context;
        let stream = unsafe { CudaStream::borrow_raw(stream, ctx) };
        let lowp = |tensor: &Tensor, writable| {
            let (shape, stride) = shape_and_strides(tensor)?;
            Ok::<_, anyhow::Error>((
                wrap::<u16>(tensor, ctx, tensor_span(shape, stride, writable)?, kind)?,
                stride,
            ))
        };
        let (q, _) = lowp(&q, false)?;
        let (k, _) = lowp(&k, false)?;
        let (v, _) = lowp(&v, false)?;
        let (o, _) = lowp(&o, false)?;
        let (dout, dout_stride) = lowp(&dout, false)?;
        let (mut dq, dq_stride) = lowp(&dq, true)?;
        let (mut dk, dk_stride) = lowp(&dk, true)?;
        let (mut dv, dv_stride) = lowp(&dv, true)?;
        let lse = wrap::<f32>(&lse, ctx, lse.numel(), Kind::Float)?;
        saved.backward.backward_strided(
            &stream,
            &saved.plan,
            [&q, &k, &v, &o, &dout],
            &lse,
            [&mut dq, &mut dk, &mut dv],
            saved.deterministic,
            dout_stride,
            [dq_stride, dk_stride, dv_stride],
        )
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn trainkit_flash_drop_plan(state: *mut c_void) {
    // SAFETY: C++ drops each plan at most once, after its last backward call.
    let _ = ffi(|| {
        drop(unsafe { Box::from_raw(state.cast::<SavedPlan>()) });
        Ok(())
    });
}
