//! Validate CUDA Oxide attention gradients against an independent FP64 oracle.

mod flash_attention_bench_support;
mod flash_attention_test_support;

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use flash_attention_bench_support::{ITERATIONS, SEED, TRIALS, WARMUP, dtype_name, measure};
use serde_json::json;
use trainkit::kernels::flash_attention::backward::LowpFlashAttentionBackward;
use trainkit::kernels::flash_attention::lowp::{
    LowpConfig, LowpDType, LowpFlashAttention, SequenceMetadata, StridedLayouts,
};
use trainkit::kernels::flash_attention::schedule::ScheduleOptions;

const SENTINEL: u16 = 0x7ff1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayoutMode {
    Dense,
    Strided,
    BroadcastQuery,
}

struct Case<'a> {
    name: &'a str,
    config: LowpConfig,
    metadata: SequenceMetadata<'a>,
    layout: LayoutMode,
}

#[derive(Parser)]
struct Args {
    /// Measure forward, backward, and training-step CUDA event latencies.
    #[arg(long)]
    bench: bool,
    /// Measure only this training case.
    #[arg(long, value_enum, requires = "bench")]
    bench_case: Option<BenchCase>,
    /// Measure only this stage.
    #[arg(long, value_enum, requires = "bench")]
    bench_stage: Option<BenchStage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum BenchCase {
    #[value(name = "d64-bf16")]
    D64Bf16,
    #[value(name = "d128-causal-bf16")]
    D128CausalBf16,
    #[value(name = "d64-fp16")]
    D64Fp16,
    #[value(name = "short-bf16")]
    ShortBf16,
    #[value(name = "short-fp16")]
    ShortFp16,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BenchStage {
    Forward,
    Backward,
    Step,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let forward = LowpFlashAttention::load(&context)?;
    let backward = LowpFlashAttentionBackward::load(&context)?;
    if args.bench {
        return benchmark(&forward, &backward, &stream, &args);
    }
    let mut seed = 0x7a2b_77a1;
    for dtype in [LowpDType::F16, LowpDType::BF16] {
        let base = LowpConfig {
            batch_size: 2,
            max_query_len: 37,
            max_key_len: 51,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            dtype,
            causal: false,
            scale: None,
            window_left: None,
            window_right: None,
            attention_chunk: 0,
            softcap: None,
        };
        let cases = [
            Case {
                name: "dense GQA",
                config: base,
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            Case {
                name: "bottom-right causal MQA with fully masked rows",
                config: LowpConfig {
                    max_query_len: 73,
                    max_key_len: 35,
                    num_kv_heads: 1,
                    head_dim: 96,
                    causal: true,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            Case {
                name: "broadcast Q, independent strides, local asymmetric window and softcap",
                config: LowpConfig {
                    head_dim: 136,
                    scale: Some(0.29),
                    window_left: Some(9),
                    window_right: Some(3),
                    softcap: Some(1.35),
                    ..base
                },
                metadata: SequenceMetadata {
                    seqused_q: Some(&[31, 15]),
                    seqused_k: Some(&[27, 49]),
                    ..SequenceMetadata::default()
                },
                layout: LayoutMode::BroadcastQuery,
            },
            Case {
                name: "packed Q/K with used row counts and empty sequence",
                config: LowpConfig {
                    batch_size: 3,
                    max_query_len: 25,
                    max_key_len: 27,
                    head_dim: 128,
                    window_left: Some(3),
                    causal: true,
                    ..base
                },
                metadata: SequenceMetadata {
                    cu_seqlens_q: Some(&[0, 23, 27, 27]),
                    cu_seqlens_k: Some(&[0, 12, 39, 45]),
                    seqused_q: Some(&[21, 4, 0]),
                    seqused_k: Some(&[11, 23, 0]),
                    ..SequenceMetadata::default()
                },
                layout: LayoutMode::Strided,
            },
            Case {
                name: "largest deterministic head dimension",
                config: LowpConfig {
                    max_query_len: 7,
                    max_key_len: 19,
                    head_dim: 192,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            Case {
                name: "non-bucket dimension rounded to 256",
                config: LowpConfig {
                    max_query_len: 13,
                    max_key_len: 23,
                    head_dim: 200,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            Case {
                name: "maximum head dimension",
                config: LowpConfig {
                    max_query_len: 13,
                    max_key_len: 23,
                    head_dim: 256,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            Case {
                name: "globally empty KV",
                config: LowpConfig {
                    max_key_len: 0,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Strided,
            },
            Case {
                name: "globally empty Q",
                config: LowpConfig {
                    max_query_len: 0,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
        ];
        for case in cases {
            check_case(&forward, &backward, &stream, &mut seed, case, false)?;
        }
        // Use a separate seed so the existing gradient cases keep their inputs.
        let mut fused_seed = 0x7a2b_77a1;
        check_case(
            &forward,
            &backward,
            &stream,
            &mut fused_seed,
            Case {
                name: "dense causal GQA across three K blocks",
                config: LowpConfig {
                    max_query_len: 96,
                    max_key_len: 96,
                    num_heads: 8,
                    head_dim: 128,
                    causal: true,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                layout: LayoutMode::Dense,
            },
            true,
        )?;
    }
    drop(backward);
    drop(forward);
    drop(stream);
    flash_attention_test_support::finish(&context)
}

#[derive(Clone, Copy)]
struct Layout {
    shape: [usize; 4],
    strides: [usize; 3],
}

impl Layout {
    fn new(shape: [usize; 4], variant: usize) -> Self {
        let [_, rows, heads, dim] = shape;
        let strides = match variant {
            0 => [rows * heads * dim, heads * dim, dim],
            1 | 3 | 5 => {
                let s = dim + variant;
                let h = rows.max(1) * s + 3;
                [heads * h + 7, s, h]
            }
            _ => {
                let h = dim + variant + 1;
                let s = heads * h + 3;
                [rows.max(1) * s + 5, s, h]
            }
        };
        Self { shape, strides }
    }

    fn offset(self, b: usize, s: usize, h: usize) -> usize {
        b * self.strides[0] + s * self.strides[1] + h * self.strides[2]
    }

    fn span(self) -> usize {
        let [b, s, h, d] = self.shape;
        if self.shape.contains(&0) {
            0
        } else {
            self.offset(b - 1, s - 1, h - 1) + d
        }
    }

    fn rows(self) -> impl Iterator<Item = std::ops::Range<usize>> {
        let [batches, rows, heads, dim] = self.shape;
        (0..batches).flat_map(move |b| {
            (0..rows).flat_map(move |s| {
                (0..heads).map(move |h| {
                    let i = self.offset(b, s, h);
                    i..i + dim
                })
            })
        })
    }

    fn sample(self, seed: &mut u32, dtype: LowpDType) -> Vec<u16> {
        let mut data = vec![SENTINEL; self.span()];
        for row in self.rows() {
            for value in &mut data[row] {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let x = ((*seed >> 24) as i32 - 128) as f32 / 128.0;
                let bits = x.to_bits();
                // Nonzero samples are exactly representable in both formats.
                *value = match dtype {
                    LowpDType::BF16 => (bits >> 16) as u16,
                    LowpDType::F16 if x == 0.0 => 0,
                    LowpDType::F16 => {
                        let exp = ((bits >> 23) & 0xff) - 112;
                        ((bits >> 16) as u16 & 0x8000)
                            | ((exp as u16) << 10)
                            | ((bits >> 13) as u16 & 0x03ff)
                    }
                };
            }
        }
        data
    }

    fn expected_zero(self) -> Vec<Option<f64>> {
        let mut result = vec![None; self.span()];
        for row in self.rows() {
            result[row].fill(Some(0.0));
        }
        result
    }
}

fn decode(value: u16, dtype: LowpDType) -> f64 {
    if dtype == LowpDType::BF16 {
        return f64::from(f32::from_bits(u32::from(value) << 16));
    }
    let sign = if value & 0x8000 == 0 { 1.0 } else { -1.0 };
    let frac = f64::from(value & 1023);
    match (value >> 10) & 31 {
        0 => sign * frac * 2.0_f64.powi(-24),
        31 if frac == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        exponent => sign * (1.0 + frac / 1024.0) * 2.0_f64.powi(i32::from(exponent) - 15),
    }
}

fn shape(config: &LowpConfig, q: bool, cu: Option<&[i32]>) -> [usize; 4] {
    let (rows, heads) = if q {
        (config.max_query_len, config.num_heads)
    } else {
        (config.max_key_len, config.num_kv_heads)
    };
    let (batches, rows) = if let Some(cu) = cu {
        (1, *cu.last().unwrap() as usize)
    } else {
        (config.batch_size, rows)
    };
    [batches, rows, heads, config.head_dim]
}

fn reference(
    case: &Case<'_>,
    [q, k, v, out, dout]: [&[u16]; 5],
    [q_layout, k_layout, v_layout, o_layout, do_layout]: [Layout; 5],
    gradients: [Layout; 3],
) -> [Vec<Option<f64>>; 3] {
    let [dq_layout, dk_layout, dv_layout] = gradients;
    let [mut dq, mut dk, mut dv] = gradients.map(Layout::expected_zero);
    let p = case.config;
    let m = &case.metadata;
    let d = p.head_dim;
    let scale = p.scale.map_or_else(|| (d as f64).sqrt().recip(), f64::from);
    let decode = |bits| decode(bits, p.dtype);
    let normalize_window =
        |width: Option<usize>, max: usize| width.filter(|&width| width < max.saturating_sub(1));
    let w_left = normalize_window(p.window_left, p.max_key_len);
    let w_right = if p.causal {
        Some(0)
    } else {
        normalize_window(p.window_right, p.max_query_len)
    };
    let sequence = |cu: Option<&[i32]>, used: Option<&[i32]>, dense: usize, b: usize| {
        let (batch, begin, physical_rows) = cu.map_or((b, 0, dense), |cu| {
            (0, cu[b] as usize, (cu[b + 1] - cu[b]) as usize)
        });
        (batch, begin, used.map_or(physical_rows, |u| u[b] as usize))
    };

    for b in 0..p.batch_size {
        let (qb, qs, q_len) = sequence(m.cu_seqlens_q, m.seqused_q, p.max_query_len, b);
        let (kb, mut ks, mut k_len) = sequence(m.cu_seqlens_k, m.seqused_k, p.max_key_len, b);
        let leftpad = m.leftpad_k.map_or(0, |pad| pad[b] as usize);
        ks += leftpad;
        k_len -= leftpad;
        for row in 0..q_len {
            let aligned = row as i64 + k_len as i64 - q_len as i64;
            let visible: Vec<_> = (0..k_len)
                .filter(|&col| {
                    let col = col as i64;
                    w_left.is_none_or(|width| col >= aligned - width as i64)
                        && w_right.is_none_or(|width| col <= aligned + width as i64)
                })
                .collect();
            if visible.is_empty() {
                continue;
            }
            for h in 0..p.num_heads {
                let kh = h / (p.num_heads / p.num_kv_heads);
                let qi = q_layout.offset(qb, qs + row, h);
                let oi = o_layout.offset(qb, qs + row, h);
                let doi = do_layout.offset(qb, qs + row, h);
                let dqi = dq_layout.offset(qb, qs + row, h);
                let corr = (0..d)
                    .map(|c| decode(dout[doi + c]) * decode(out[oi + c]))
                    .sum::<f64>();
                let scores: Vec<_> = visible
                    .iter()
                    .map(|&col| {
                        let ki = k_layout.offset(kb, ks + col, kh);
                        let raw = scale
                            * (0..d)
                                .map(|c| decode(q[qi + c]) * decode(k[ki + c]))
                                .sum::<f64>();
                        if let Some(cap) = p.softcap {
                            let cap = f64::from(cap);
                            let t = (raw / cap).tanh();
                            (cap * t, 1.0 - t * t)
                        } else {
                            (raw, 1.0)
                        }
                    })
                    .collect();
                let max = scores
                    .iter()
                    .map(|&(score, _)| score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let sum = scores
                    .iter()
                    .map(|&(score, _)| (score - max).exp())
                    .sum::<f64>();
                for (&col, &(score, dtanh)) in visible.iter().zip(&scores) {
                    let prob = (score - max).exp() / sum;
                    let ki = k_layout.offset(kb, ks + col, kh);
                    let vi = v_layout.offset(kb, ks + col, kh);
                    let dki = dk_layout.offset(kb, ks + col, kh);
                    let dvi = dv_layout.offset(kb, ks + col, kh);
                    let dp = (0..d)
                        .map(|c| decode(dout[doi + c]) * decode(v[vi + c]))
                        .sum::<f64>();
                    let ds = prob * (dp - corr) * dtanh * scale;
                    for c in 0..d {
                        *dq[dqi + c].as_mut().unwrap() += ds * decode(k[ki + c]);
                        *dk[dki + c].as_mut().unwrap() += ds * decode(q[qi + c]);
                        *dv[dvi + c].as_mut().unwrap() += prob * decode(dout[doi + c]);
                    }
                }
            }
        }
    }
    [dq, dk, dv]
}

fn check_case(
    forward: &LowpFlashAttention,
    backward: &LowpFlashAttentionBackward,
    stream: &Arc<CudaStream>,
    seed: &mut u32,
    case: Case<'_>,
    check_both_modes: bool,
) -> Result<()> {
    let p = case.config;
    let dtype = p.dtype;
    let name = format!("{dtype:?} D={} {}", p.head_dim, case.name);
    let qs = shape(&p, true, case.metadata.cu_seqlens_q);
    let ks = shape(&p, false, case.metadata.cu_seqlens_k);
    let layout = |shape, variant| {
        Layout::new(
            shape,
            if case.layout != LayoutMode::Dense {
                variant
            } else {
                0
            },
        )
    };
    let [mut qa, ka, va, oa, doa] = [
        layout(qs, 1),
        layout(ks, 2),
        layout(ks, 3),
        layout(qs, 4),
        layout(qs, 5),
    ];
    if case.layout == LayoutMode::BroadcastQuery {
        qa.strides[1] = 0;
    }
    let gradients = [layout(qs, 6), layout(ks, 1), layout(ks, 4)];
    let [q, k, v, dout] = [qa, ka, va, doa].map(|layout| layout.sample(seed, dtype));
    let dev = |data: &[u16]| DeviceBuffer::from_host(stream, data);
    let qd = dev(&q)?;
    let kd = dev(&k)?;
    let vd = dev(&v)?;
    let dod = dev(&dout)?;
    let mut od = dev(&vec![SENTINEL; oa.span()])?;
    let plan = forward.prepare(
        stream,
        p,
        StridedLayouts {
            query: qa.strides,
            key: ka.strides,
            value: va.strides,
            output: oa.strides,
        },
        case.metadata,
    )?;
    let mut lse = DeviceBuffer::zeroed(stream, plan.lse_elements())?;
    forward.forward(stream, &plan, &qd, &kd, &vd, &mut od, &mut lse)?;
    let out = od.to_host_vec(stream)?;
    let inputs = [&qd, &kd, &vd, &od, &dod];
    let run = |deterministic| -> Result<[Vec<u16>; 3]> {
        let [dq, dk, dv] = gradients.map(|a| dev(&vec![SENTINEL; a.span()]));
        let [mut dq, mut dk, mut dv] = [dq?, dk?, dv?];
        let outputs = [&mut dq, &mut dk, &mut dv];
        if case.layout != LayoutMode::Dense {
            backward.backward_strided(
                stream,
                &plan,
                inputs,
                &lse,
                outputs,
                deterministic,
                doa.strides,
                gradients.map(|a| a.strides),
            )?;
        } else {
            backward.backward(stream, &plan, inputs, &lse, outputs, deterministic)?;
        }
        Ok([
            dq.to_host_vec(stream)?,
            dk.to_host_vec(stream)?,
            dv.to_host_vec(stream)?,
        ])
    };
    let saved = reference(
        &case,
        [&q, &k, &v, &out, &dout],
        [qa, ka, va, oa, doa],
        gradients,
    );
    let deterministic = p.head_dim <= 192;
    let actual = run(deterministic).with_context(|| name.clone())?;
    if deterministic {
        ensure!(
            actual == run(true)?,
            "{name}: deterministic gradients changed"
        );
    } else {
        let error = run(true).expect_err("rounded-256 deterministic backward was accepted");
        ensure!(
            error.to_string().contains("256"),
            "{name}: unexpected deterministic error: {error}"
        );
    }

    let (atol, rtol) = match dtype {
        LowpDType::F16 => (0.0005, 0.006),
        LowpDType::BF16 => (0.003, 0.025),
    };
    let check = |actual: [Vec<u16>; 3], deterministic: bool| -> Result<()> {
        let mut max_errors = [0.0_f64; 3];
        for (grad, (output, expected)) in actual.into_iter().zip(&saved).enumerate() {
            for (i, (bits, &want)) in output.into_iter().zip(expected).enumerate() {
                if let Some(want) = want {
                    let got = decode(bits, dtype);
                    let absolute = (want - got).abs();
                    ensure!(
                        absolute <= atol + rtol * want.abs(),
                        "{name}: deterministic={deterministic}, gradient {grad} element {i}: expected {want}, got {got}",
                    );
                    max_errors[grad] = max_errors[grad].max(absolute);
                } else {
                    ensure!(
                        bits == SENTINEL,
                        "{name}: gradient {grad} layout gap overwritten at {i}"
                    );
                }
            }
        }
        println!(
            "{name}: dQ {:.3e}, dK {:.3e}, dV {:.3e}, deterministic={deterministic}",
            max_errors[0], max_errors[1], max_errors[2]
        );
        Ok(())
    };
    check(actual, deterministic)?;
    if check_both_modes {
        check(
            run(false).with_context(|| format!("{name}: nondeterministic backward"))?,
            false,
        )?;
    }
    Ok(())
}

fn benchmark(
    forward: &LowpFlashAttention,
    backward: &LowpFlashAttentionBackward,
    stream: &Arc<CudaStream>,
    args: &Args,
) -> Result<()> {
    let ctx = stream.context();
    println!(
        "{}",
        json!({
            "backend": "cuda_oxide",
            "api": "Native LowpFlashAttention::forward + LowpFlashAttentionBackward::backward",
            "device": ctx.device_name()?,
            "capability": ctx.compute_capability()?,
            "sm_count": ctx.multiprocessor_count()?,
            "seed": SEED,
            "input_distribution": "uniform lowp [-1,1)",
            "warmup": WARMUP,
            "iterations": ITERATIONS,
            "trials": TRIALS,
            "timing": "CUDA events on the current stream",
            "preallocated": "Q/K/V/O/dO/LSE/dQ/dK/dV and reusable forward plan",
            "forward_boundary": "one forward call",
            "backward_boundary": "one backward call with precomputed O/LSE",
            "step_boundary": "one forward call followed by one backward call",
        })
    );
    let mut reference_seed = SEED;
    for (case, seq, kv_heads, dim, causal, dtype) in [
        (BenchCase::D64Bf16, 256, 8, 64, false, LowpDType::BF16),
        (
            BenchCase::D128CausalBf16,
            512,
            2,
            128,
            true,
            LowpDType::BF16,
        ),
        (BenchCase::D64Fp16, 256, 8, 64, false, LowpDType::F16),
        (BenchCase::ShortBf16, 32, 2, 128, true, LowpDType::BF16),
        (BenchCase::ShortFp16, 32, 2, 128, true, LowpDType::F16),
    ] {
        let (batch, heads) = (2, 8);
        let config = LowpConfig {
            batch_size: batch,
            max_query_len: seq,
            max_key_len: seq,
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim: dim,
            dtype,
            causal,
            scale: None,
            window_left: None,
            window_right: None,
            attention_chunk: 0,
            softcap: None,
        };
        let q_layout = Layout::new([batch, seq, heads, dim], 0);
        let kv_layout = Layout::new([batch, seq, kv_heads, dim], 0);
        // Keep the initial two BF16 cases on the original benchmark's RNG stream.
        let reference = matches!(case, BenchCase::D64Bf16 | BenchCase::D128CausalBf16);
        let mut seed = if reference { reference_seed } else { SEED };
        let selected = args.bench_case.is_none_or(|requested| requested == case);
        if !selected && case != BenchCase::D64Bf16 {
            continue;
        }
        let input_seed = seed;
        let inputs = [q_layout, kv_layout, kv_layout, q_layout]
            .map(|layout| layout.sample(&mut seed, dtype));
        if case == BenchCase::D64Bf16 {
            reference_seed = seed;
        }
        if !selected {
            continue;
        }
        let [q, k, v, dout] = inputs.map(|input| DeviceBuffer::from_host(stream, &input));
        let [q, k, v, dout] = [q?, k?, v?, dout?];
        let plan = forward.prepare_with_schedule(
            stream,
            config,
            StridedLayouts {
                query: q_layout.strides,
                key: kv_layout.strides,
                value: kv_layout.strides,
                output: q_layout.strides,
            },
            SequenceMetadata::default(),
            ScheduleOptions {
                num_splits: Some(1),
                ..ScheduleOptions::default()
            },
        )?;
        let mut out = DeviceBuffer::zeroed(stream, q_layout.span())?;
        let mut lse = DeviceBuffer::zeroed(stream, plan.lse_elements())?;
        let [dq, dk, dv] = [q_layout, kv_layout, kv_layout]
            .map(|layout| DeviceBuffer::zeroed(stream, layout.span()));
        let [mut dq, mut dk, mut dv] = [dq?, dk?, dv?];
        let run_forward = |out: &mut DeviceBuffer<u16>, lse: &mut DeviceBuffer<f32>| {
            forward.forward(stream, &plan, &q, &k, &v, out, lse)
        };
        let mut run_backward = |out: &DeviceBuffer<u16>, lse: &DeviceBuffer<f32>| {
            backward.backward(
                stream,
                &plan,
                [&q, &k, &v, out, &dout],
                lse,
                [&mut dq, &mut dk, &mut dv],
                false,
            )
        };
        let stages: Vec<_> = args.bench_stage.map_or_else(
            || vec![BenchStage::Forward, BenchStage::Backward, BenchStage::Step],
            |stage| vec![stage],
        );
        for stage in stages {
            let (name, stats) = match stage {
                BenchStage::Forward => (
                    "forward",
                    measure(stream, batch * seq, || run_forward(&mut out, &mut lse))?,
                ),
                BenchStage::Backward => {
                    run_forward(&mut out, &mut lse)?;
                    (
                        "backward",
                        measure(stream, batch * seq, || run_backward(&out, &lse))?,
                    )
                }
                BenchStage::Step => (
                    "step",
                    measure(stream, batch * seq, || {
                        run_forward(&mut out, &mut lse)?;
                        run_backward(&out, &lse)
                    })?,
                ),
            };
            let mut row = json!({
                "mode": "train",
                "case": case.to_possible_value().unwrap().get_name(),
                "stage": name,
                "dtype": dtype_name(dtype),
                "input_seed": input_seed,
                "batch": batch,
                "query_len": seq,
                "key_len": seq,
                "q_heads": heads,
                "kv_heads": kv_heads,
                "head_dim": dim,
                "causal": causal,
                "deterministic": false,
                "splits": 1,
                "page_size": null,
                "scheduler_reused": true,
            });
            row.as_object_mut()
                .unwrap()
                .extend(stats.as_object().unwrap().clone());
            println!("{row}");
        }
    }
    Ok(())
}
