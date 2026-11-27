mod flash_attention_test_support;

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, ensure};
use cuda_core::{CudaContext, completion};
use tch::{Device, Kind, Tensor, nn, nn::ModuleT, no_grad};
use trainkit::kernels::flash_attention::{
    cache::CacheMetadata,
    lowp::{LowpConfig, LowpDType, StridedLayouts},
    schedule::ScheduleOptions,
};
use trainkit::torch::{
    kernels::flash_attention::{
        CacheAppendTensors, FlashAttentionOptions, SequenceTensorMetadata, flash_attn,
        flash_attn_combine, flash_attn_qkv_packed, flash_attn_with_kvcache,
        flash_attn_with_tensor_metadata, get_scheduler_metadata,
    },
    models::vit::{VisionTransformer, VitConfig},
};

unsafe extern "C" {
    fn trainkit_flash_test_stream_enter(device: i32, guard: *mut *mut c_void) -> *const c_char;
    fn trainkit_flash_test_stream_exit(guard: *mut c_void);
}

fn main() -> Result<()> {
    let context = CudaContext::new(0)?;
    std::thread::spawn(check_tch)
        .join()
        .map_err(|_| anyhow::anyhow!("tch validation thread panicked"))??;
    // The worker has dropped its thread-local modules. Two retirement events
    // give older, already completed work a chance to drop its owners too.
    for _ in 0..2 {
        let stream = context.default_stream();
        completion::retain_until_complete((), &stream)?;
        drop(stream);
        flash_attention_test_support::finish(&context)?;
    }
    Ok(())
}

fn check_tch() -> Result<()> {
    tch::manual_seed(2026);
    let device = Device::Cuda(0);
    // Exercise the current-stream bridge independently of legacy stream zero.
    let _stream = PooledStream::enter(0)?;
    for kind in [Kind::Half, Kind::BFloat16] {
        check_separate(kind, device, false)?;
        check_packed(kind, device)?;
        check_varlen(kind, device)?;
        check_decode(kind, device, 1, 64)?;
    }
    check_decode(Kind::BFloat16, device, 17, 256)?;
    check_combine_and_schedule(device)?;
    check_vit(device)?;
    for kind in [Kind::Half, Kind::BFloat16] {
        check_separate(kind, device, true)?;
        println!("tch non-default stream D128 causal GQA {kind:?} passed");
    }
    println!(
        "PyTorch non-default stream, Autograd, packed/varlen/cache, combine, scheduler reuse, and ViT passed"
    );
    Ok(())
}

struct PooledStream(*mut c_void);

impl PooledStream {
    fn enter(device: i32) -> Result<Self> {
        let mut guard = ptr::null_mut();
        // SAFETY: the C++ bridge returns an owned c10 pooled stream guard.
        let error = unsafe { trainkit_flash_test_stream_enter(device, &mut guard) };
        if !error.is_null() {
            anyhow::bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
        }
        Ok(Self(guard))
    }
}

impl Drop for PooledStream {
    fn drop(&mut self) {
        unsafe { trainkit_flash_test_stream_exit(self.0) };
    }
}

fn check_separate(kind: Kind, device: Device, causal: bool) -> Result<()> {
    let (queries, keys, dim) = if causal { (64, 64, 128) } else { (33, 47, 64) };
    let q = (Tensor::randn([2, queries, 4, dim], (kind, device)) * 0.5).set_requires_grad(true);
    let k = (Tensor::randn([2, keys, 2, dim], (kind, device)) * 0.5).set_requires_grad(true);
    let v = Tensor::randn([2, keys, 2, dim], (kind, device)).set_requires_grad(true);
    let (out, lse) = flash_attn(
        &q,
        &k,
        &v,
        FlashAttentionOptions {
            causal,
            deterministic: !causal,
            ..Default::default()
        },
        Default::default(),
    )?;
    let grad = Tensor::randn_like(&out);
    let gradients = Tensor::f_run_backward(
        &[(&out * &grad).sum(Kind::Float)],
        &[&q, &k, &v],
        false,
        false,
    )?;
    let reference = [&q, &k, &v].map(|x| x.detach().to_kind(Kind::Float).set_requires_grad(true));
    let q_ref = reference[0].transpose(1, 2);
    let k_ref = reference[1]
        .transpose(1, 2)
        .repeat_interleave_self_int(2, Some(1), None);
    let v_ref = reference[2]
        .transpose(1, 2)
        .repeat_interleave_self_int(2, Some(1), None);
    let mut scores = q_ref.matmul(&k_ref.transpose(-2, -1)) / (dim as f64).sqrt();
    if causal {
        let upper = Tensor::ones([queries, keys], (Kind::Bool, device)).triu(1);
        scores = scores.masked_fill(&upper, f64::NEG_INFINITY);
    }
    let expected = scores
        .softmax(-1, Kind::Float)
        .matmul(&v_ref)
        .transpose(1, 2);
    let expected_lse = scores.logsumexp([-1], false);
    let expected_grads = Tensor::f_run_backward(
        &[(&expected * grad.to_kind(Kind::Float)).sum(Kind::Float)],
        &reference,
        false,
        false,
    )?;
    let atol = if kind == Kind::Half { 0.002 } else { 0.012 };
    ensure!(
        out.to_kind(Kind::Float)
            .allclose(&expected, 0.015, atol, false),
        "separate output {kind:?}"
    );
    ensure!(
        lse.allclose(&expected_lse, 1e-5, 1e-5, false),
        "separate LSE {kind:?}"
    );
    ensure!(
        !lse.requires_grad(),
        "LSE must be marked non-differentiable"
    );
    for (actual, expected) in gradients.iter().zip(expected_grads) {
        ensure!(
            actual
                .to_kind(Kind::Float)
                .allclose(&expected, 0.02, atol, false),
            "separate gradient {kind:?}"
        );
    }
    Ok(())
}

fn check_packed(kind: Kind, device: Device) -> Result<()> {
    let qkv = Tensor::randn([2, 19, 3, 2, 64], (kind, device)).set_requires_grad(true);
    let (o, lse) = flash_attn_qkv_packed(&qkv, Default::default(), Default::default())?;
    ensure!(o.size() == [2, 19, 2, 64] && lse.size() == [2, 2, 19]);
    o.square().mean(Kind::Float).f_backward()?;
    let gradient = qkv.grad();
    ensure!(gradient.size() == qkv.size() && gradient.isfinite().all().int64_value(&[]) != 0);
    ensure!(gradient.abs().sum(Kind::Float).double_value(&[]) > 0.0);
    Ok(())
}

fn check_varlen(kind: Kind, device: Device) -> Result<()> {
    let qkv = Tensor::randn([17, 3, 2, 64], (kind, device)).set_requires_grad(true);
    let offsets = Tensor::from_slice(&[0_i32, 4, 4, 17]).to_device(device);
    let (o, lse) = flash_attn_with_tensor_metadata(
        &qkv.select(1, 0),
        &qkv.select(1, 1),
        &qkv.select(1, 2),
        FlashAttentionOptions {
            max_query_len: Some(13),
            max_key_len: Some(13),
            causal: true,
            ..Default::default()
        },
        SequenceTensorMetadata {
            cu_seqlens_q: Some(&offsets),
            cu_seqlens_k: Some(&offsets),
            ..Default::default()
        },
    )?;
    ensure!(o.size() == [17, 2, 64] && lse.size() == [2, 17]);
    ensure!(lse.isfinite().all().int64_value(&[]) != 0);
    o.mean(Kind::Float).f_backward()?;
    ensure!(qkv.grad().isfinite().all().int64_value(&[]) != 0);
    Ok(())
}

fn check_decode(kind: Kind, device: Device, queries: i64, dim: i64) -> Result<()> {
    let q = Tensor::zeros([1, queries, 2, dim], (kind, device));
    let mut k = Tensor::zeros([1, queries.max(8), 1, dim], (kind, device));
    let mut v = Tensor::zeros_like(&k);
    let k_new = Tensor::ones([1, 1, 1, dim], (kind, device));
    let v_new = Tensor::full([1, 1, 1, dim], 3.0, (kind, device));
    let version = k.internal_version();
    let (o, lse) = flash_attn_with_kvcache(
        &q,
        &mut k,
        &mut v,
        Default::default(),
        CacheMetadata {
            cache_batches: 1,
            page_table: None,
            kv_batch_idx: None,
            cu_seqlens_q: None,
            seqused_q: None,
            seqused_k: Some(&[0]),
            leftpad_k: None,
        },
        Some(CacheAppendTensors {
            key: &k_new,
            value: &v_new,
            cu_seqlens_k_new: None,
            rotary: None,
        }),
        ScheduleOptions {
            num_splits: Some(2),
            sm_margin: 0,
        },
    )?;
    ensure!(k.internal_version() == version + 1 && v.internal_version() == version + 1);
    ensure!(k.select(1, 0).equal(&k_new.select(1, 0)));
    ensure!(v.select(1, 0).equal(&v_new.select(1, 0)));
    ensure!(o.eq(3.0).all().int64_value(&[]) != 0 && lse.eq(0.0).all().int64_value(&[]) != 0);
    println!("tch cache append {kind:?}, Q={queries}, D={dim} passed");
    Ok(())
}

fn check_combine_and_schedule(device: Device) -> Result<()> {
    let opts = (Kind::Float, device);
    let partial_output = Tensor::stack(
        &[
            Tensor::full([1, 3, 1, 8], 2.0, opts),
            Tensor::full([1, 3, 1, 8], 6.0, opts),
        ],
        0,
    );
    let partial_stats = Tensor::stack(
        &[
            Tensor::zeros([1, 1, 3], opts),
            Tensor::full([1, 1, 3], 3.0_f64.ln(), opts),
        ],
        0,
    )
    .transpose(2, 3);
    let (out, lse) = flash_attn_combine(&partial_output, &partial_stats, Some(Kind::BFloat16))?;
    ensure!(out.kind() == Kind::BFloat16 && out.eq(5.0).all().int64_value(&[]) != 0);
    ensure!(lse.size() == [1, 3, 1] && lse.stride()[1] == 1);
    ensure!((lse - 4.0_f64.ln()).abs().max().double_value(&[]) < 1e-6);

    let opts = (Kind::Half, device);
    let q = Tensor::randn([1, 1, 2, 64], opts);
    let k = Tensor::randn([1, 128, 1, 64], opts);
    let v = Tensor::randn_like(&k);
    let plan = get_scheduler_metadata(
        0,
        LowpConfig {
            batch_size: 1,
            max_query_len: 1,
            max_key_len: 128,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 64,
            dtype: LowpDType::F16,
            causal: false,
            scale: None,
            window_left: None,
            window_right: None,
            attention_chunk: 0,
            softcap: None,
        },
        StridedLayouts {
            query: [128, 128, 64],
            key: [8192, 64, 64],
            value: [8192, 64, 64],
            output: [128, 128, 64],
        },
        Default::default(),
        ScheduleOptions {
            num_splits: Some(2),
            sm_margin: 1,
        },
    )?;
    ensure!(plan.scheduler_metadata().num_splits() == 2);
    let (o1, l1) = plan.forward(&q, &k, &v)?;
    let (o2, l2) = plan.forward(&q, &k, &v)?;
    ensure!(
        o1.equal(&o2) && l1.equal(&l2),
        "prepared metadata reuse differs"
    );
    let (expected, lse) = flash_attn(&q, &k, &v, Default::default(), Default::default())?;
    ensure!(o1.allclose(&expected, 0.002, 0.002, false));
    ensure!(l1.allclose(&lse, 1e-5, 1e-5, false));
    Ok(())
}

fn check_vit(device: Device) -> Result<()> {
    let mut store = nn::VarStore::new(device);
    let model = VisionTransformer::new(
        &store.root(),
        VitConfig {
            img_size: 16,
            patch_size: 4,
            embed_dim: 128,
            num_heads: 2,
            num_layers: 2,
            mlp_dim: 256,
            num_classes: 7,
            dropout: 0.0,
            ..Default::default()
        },
    );
    store.set_kind(Kind::BFloat16);
    let image = Tensor::randn([2, 3, 16, 16], (Kind::BFloat16, device));
    let expected = no_grad(|| model.forward_t(&image, false));
    let actual = model.with_flash_attention().forward_t(&image, true);
    ensure!(
        actual.allclose(&expected, 0.03, 0.045, false),
        "ViT logits differ"
    );
    actual.square().mean(Kind::Float).f_backward()?;
    let variables = store.variables();
    let gradient = variables
        .iter()
        .find(|(name, _)| name.ends_with("q_proj.weight"))
        .expect("ViT separate Q projection exists")
        .1
        .grad();
    ensure!(gradient.defined() && gradient.isfinite().all().int64_value(&[]) != 0);
    ensure!(gradient.abs().sum(Kind::Float).double_value(&[]) > 0.0);
    Ok(())
}
