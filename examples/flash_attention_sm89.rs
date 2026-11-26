//! Independent FP64 reference for the Ada low-precision attention entry point.

mod flash_attention_test_support;

use anyhow::{Context, Result, ensure};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use trainkit::kernels::flash_attention::lowp::{
    LowpConfig, LowpDType, LowpFlashAttention, SequenceMetadata, StridedLayouts,
};

const UNWRITTEN: u16 = 0x7fc1;

struct Case<'a> {
    name: &'a str,
    config: LowpConfig,
    metadata: SequenceMetadata<'a>,
    strided: bool,
}

fn main() -> Result<()> {
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let attention = LowpFlashAttention::load(&context)?;
    let mut seed = 0x936b_40cf;
    for dtype in [LowpDType::F16, LowpDType::BF16] {
        let base = LowpConfig {
            batch_size: 2,
            max_query_len: 37,
            max_key_len: 79,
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
        for dim in [8, 64, 72, 96, 104, 128, 136, 192, 200, 256] {
            run_case(
                &attention,
                &stream,
                &mut seed,
                Case {
                    name: "dense GQA head-dimension buckets",
                    config: LowpConfig {
                        head_dim: dim,
                        ..base
                    },
                    metadata: SequenceMetadata::default(),
                    strided: false,
                },
            )?;
        }
        let cases = [
            Case {
                name: "rectangular causal MQA with fully masked prefix",
                config: LowpConfig {
                    max_query_len: 79,
                    max_key_len: 35,
                    num_heads: 5,
                    num_kv_heads: 1,
                    causal: true,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                strided: false,
            },
            Case {
                name: "strided Q/K/V/O with asymmetric window and softcap",
                config: LowpConfig {
                    head_dim: 96,
                    window_left: Some(11),
                    window_right: Some(4),
                    softcap: Some(1.7),
                    scale: Some(0.72),
                    ..base
                },
                metadata: SequenceMetadata::default(),
                strided: true,
            },
            Case {
                name: "one-sided window with oversized opposite window",
                config: LowpConfig {
                    window_left: Some(3),
                    window_right: Some(120),
                    ..base
                },
                metadata: SequenceMetadata::default(),
                strided: false,
            },
            Case {
                name: "rectangular causal chunk and local window",
                config: LowpConfig {
                    max_query_len: 58,
                    max_key_len: 35,
                    causal: true,
                    window_left: Some(7),
                    window_right: Some(7),
                    attention_chunk: 9,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                strided: false,
            },
            Case {
                name: "packed Q/K with empty batch, effective lengths, left padding and chunks",
                config: LowpConfig {
                    batch_size: 4,
                    max_query_len: 40,
                    max_key_len: 38,
                    head_dim: 104,
                    window_left: Some(4),
                    window_right: Some(12),
                    attention_chunk: 6,
                    softcap: Some(0.9),
                    ..base
                },
                metadata: SequenceMetadata {
                    cu_seqlens_q: Some(&[0, 38, 38, 43, 60]),
                    cu_seqlens_k: Some(&[0, 23, 61, 61, 88]),
                    seqused_q: Some(&[34, 0, 3, 16]),
                    seqused_k: Some(&[20, 36, 0, 25]),
                    leftpad_k: Some(&[4, 3, 0, 5]),
                    ..SequenceMetadata::default()
                },
                strided: true,
            },
            Case {
                name: "dense Q with packed KV, one effective KV length zero",
                config: LowpConfig {
                    max_query_len: 29,
                    max_key_len: 44,
                    causal: true,
                    ..base
                },
                metadata: SequenceMetadata {
                    cu_seqlens_k: Some(&[0, 14, 58]),
                    seqused_k: Some(&[8, 44]),
                    leftpad_k: Some(&[8, 2]),
                    ..SequenceMetadata::default()
                },
                strided: false,
            },
            Case {
                name: "packed Q with dense KV, all effective lengths zero",
                config: LowpConfig {
                    max_query_len: 9,
                    max_key_len: 20,
                    ..base
                },
                metadata: SequenceMetadata {
                    cu_seqlens_q: Some(&[0, 6, 15]),
                    seqused_q: Some(&[2, 9]),
                    seqused_k: Some(&[0, 7]),
                    leftpad_k: Some(&[0, 7]),
                    ..SequenceMetadata::default()
                },
                strided: true,
            },
            Case {
                name: "globally empty dense KV fills all query rows",
                config: LowpConfig {
                    max_key_len: 0,
                    ..base
                },
                metadata: SequenceMetadata {
                    seqused_q: Some(&[5, 0]),
                    ..SequenceMetadata::default()
                },
                strided: true,
            },
            Case {
                name: "globally empty packed KV with nonempty maximum length",
                config: LowpConfig {
                    max_key_len: 14,
                    ..base
                },
                metadata: SequenceMetadata {
                    cu_seqlens_q: Some(&[0, 10, 16]),
                    cu_seqlens_k: Some(&[0, 0, 0]),
                    seqused_q: Some(&[7, 0]),
                    ..SequenceMetadata::default()
                },
                strided: false,
            },
            Case {
                name: "globally empty Q",
                config: LowpConfig {
                    max_query_len: 0,
                    ..base
                },
                metadata: SequenceMetadata::default(),
                strided: false,
            },
        ];
        for case in cases {
            run_case(&attention, &stream, &mut seed, case)?;
        }
    }
    drop(attention);
    drop(stream);
    flash_attention_test_support::finish(&context)
}

#[derive(Clone, Copy)]
struct Addressing {
    strides: [usize; 3],
    batches: usize,
    rows: usize,
    heads: usize,
    dim: usize,
    packed: bool,
}

impl Addressing {
    fn new(config: &LowpConfig, query: bool, offsets: Option<&[i32]>, layout: usize) -> Self {
        let packed = offsets.is_some();
        let batches = if packed { 1 } else { config.batch_size };
        let dim = config.head_dim;
        let (max_rows, heads) = if query {
            (config.max_query_len, config.num_heads)
        } else {
            (config.max_key_len, config.num_kv_heads)
        };
        let rows = offsets.map_or(max_rows, |cu| *cu.last().unwrap() as usize);
        let strides = match layout {
            0 => [rows * heads * dim, heads * dim, dim],
            1 | 3 => {
                let seq_stride = dim + layout;
                let head_stride = seq_stride * rows.max(1) + 3;
                [head_stride * heads + 13, seq_stride, head_stride]
            }
            _ => {
                let head_stride = dim + 5;
                let seq_stride = head_stride * heads + 7;
                [seq_stride * rows.max(1) + 11, seq_stride, head_stride]
            }
        };
        Self {
            strides,
            batches,
            rows,
            heads,
            dim,
            packed,
        }
    }

    fn offset(&self, batch: usize, physical_row: usize, head: usize) -> usize {
        let [b, s, h] = self.strides;
        (if self.packed { 0 } else { batch }) * b + physical_row * s + head * h
    }

    fn elements(&self) -> usize {
        if self.rows == 0 {
            0
        } else {
            self.offset(self.batches - 1, self.rows - 1, self.heads - 1) + self.dim
        }
    }

    fn inputs(&self, seed: &mut u32, dtype: LowpDType) -> Vec<u16> {
        let mut values = vec![UNWRITTEN; self.elements()];
        for batch in 0..self.batches {
            for row in 0..self.rows {
                for head in 0..self.heads {
                    let offset = self.offset(batch, row, head);
                    for value in &mut values[offset..offset + self.dim] {
                        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let sample = ((*seed >> 21) as i32 - 1024) as f32 / 512.0;
                        let bits = sample.to_bits();
                        // Inputs are exactly representable in FP16. For BF16,
                        // round the F32 significand to nearest, ties to even.
                        *value = match dtype {
                            LowpDType::F16 if sample == 0.0 => 0,
                            LowpDType::F16 => {
                                let exp = ((bits >> 23) & 255) as i32 - 112;
                                ((bits >> 16) as u16 & 0x8000)
                                    | ((exp as u16) << 10)
                                    | ((bits >> 13) as u16 & 0x03ff)
                            }
                            LowpDType::BF16 => ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16,
                        };
                    }
                }
            }
        }
        values
    }
}

fn decode(value: u16, dtype: LowpDType) -> f64 {
    match dtype {
        LowpDType::BF16 => f64::from(f32::from_bits(u32::from(value) << 16)),
        LowpDType::F16 => {
            let sign = if value & 0x8000 == 0 { 1.0 } else { -1.0 };
            let mantissa = f64::from(value & 1023);
            let exponent = i32::from((value >> 10) & 31);
            sign * match exponent {
                0 => mantissa * 2.0_f64.powi(-24),
                31 if mantissa == 0.0 => f64::INFINITY,
                31 => f64::NAN,
                _ => (1.0 + mantissa / 1024.0) * 2.0_f64.powi(exponent - 15),
            }
        }
    }
}

fn sequence_extent(max_len: usize, offsets: Option<&[i32]>, batch: usize) -> (usize, usize) {
    offsets.map_or((0, max_len), |cu| {
        (cu[batch] as usize, (cu[batch + 1] - cu[batch]) as usize)
    })
}

fn visible(case: &Case<'_>, center: i64, key: i64) -> bool {
    let config = &case.config;
    let left = config
        .window_left
        .filter(|&window| window < config.max_key_len.saturating_sub(1));
    let right = if config.causal {
        Some(0)
    } else {
        config
            .window_right
            .filter(|&window| window < config.max_query_len.saturating_sub(1))
    };
    let local = left.is_none_or(|left| key >= center - left as i64)
        && right.is_none_or(|right| key <= center + right as i64);
    let chunk = config.attention_chunk as i64;
    local && (chunk == 0 || key.div_euclid(chunk) == center.div_euclid(chunk))
}

struct Expected {
    output: Vec<Option<f64>>,
    lse: Vec<Option<f64>>,
    masked_rows: Vec<std::ops::Range<usize>>,
}

fn reference(case: &Case<'_>, addressing: [Addressing; 4], qkv: [&[u16]; 3]) -> Expected {
    let [qa, ka, va, oa] = addressing;
    let [q, k, v] = qkv;
    let config = &case.config;
    let metadata = &case.metadata;
    let mut output = vec![None; oa.elements()];
    let mut masked_rows = Vec::new();
    let mut lse = vec![None; qa.rows * qa.batches * qa.heads];
    let scale = config
        .scale
        .map_or_else(|| (qa.dim as f64).sqrt().recip(), f64::from);
    let glob_empty_k = ka.rows == 0;
    let decode = |bits| decode(bits, config.dtype);

    for batch in 0..config.batch_size {
        let (q_start, q_extent) =
            sequence_extent(config.max_query_len, metadata.cu_seqlens_q, batch);
        let (k_start, k_extent) = sequence_extent(config.max_key_len, metadata.cu_seqlens_k, batch);
        let q_len = if glob_empty_k {
            q_extent
        } else {
            metadata
                .seqused_q
                .map_or(q_extent, |lengths| lengths[batch] as usize)
        };
        let leftpad = metadata
            .leftpad_k
            .map_or(0, |padding| padding[batch] as usize);
        let k_len = metadata
            .seqused_k
            .map_or(k_extent, |lengths| lengths[batch] as usize)
            - leftpad;
        for row in 0..q_len {
            let center = row as i64 + k_len as i64 - q_len as i64;
            for head in 0..qa.heads {
                let q_off = qa.offset(batch, q_start + row, head);
                let o_off = oa.offset(batch, q_start + row, head);
                let lse_off = if qa.packed {
                    head * qa.rows + q_start + row
                } else {
                    (batch * qa.heads + head) * qa.rows + row
                };
                let kv_head = head / (qa.heads / ka.heads);
                let mut scores = Vec::new();
                for col in 0..k_len {
                    if !visible(case, center, col as i64) {
                        continue;
                    }
                    let k_off = ka.offset(batch, k_start + leftpad + col, kv_head);
                    let raw = (0..qa.dim)
                        .map(|d| decode(q[q_off + d]) * decode(k[k_off + d]))
                        .sum::<f64>()
                        * scale;
                    let score = config.softcap.map_or(raw, |cap| {
                        let cap = f64::from(cap);
                        cap * (raw / cap).tanh()
                    });
                    scores.push((col, score));
                }
                let out_row = &mut output[o_off..o_off + oa.dim];
                out_row.fill(Some(0.0));
                if scores.is_empty() {
                    masked_rows.push(o_off..o_off + oa.dim);
                    lse[lse_off] = Some(if glob_empty_k {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    });
                    continue;
                }
                let max = scores
                    .iter()
                    .map(|&(_, x)| x)
                    .fold(f64::NEG_INFINITY, f64::max);
                let denom = scores.iter().map(|&(_, x)| (x - max).exp()).sum::<f64>();
                lse[lse_off] = Some(max + denom.ln());
                for (col, x) in scores {
                    let weight = (x - max).exp() / denom;
                    let v_off = va.offset(batch, k_start + leftpad + col, kv_head);
                    for (element, &bits) in out_row.iter_mut().zip(&v[v_off..v_off + va.dim]) {
                        *element = Some(element.unwrap() + weight * decode(bits));
                    }
                }
            }
        }
    }
    Expected {
        output,
        lse,
        masked_rows,
    }
}

fn run_case(
    attention: &LowpFlashAttention,
    stream: &CudaStream,
    seed: &mut u32,
    case: Case<'_>,
) -> Result<()> {
    let config = &case.config;
    let dtype = config.dtype;
    let name = format!("{:?} d={} {}", dtype, config.head_dim, case.name);
    let q_offsets = case.metadata.cu_seqlens_q;
    let k_offsets = case.metadata.cu_seqlens_k;
    let strided = usize::from(case.strided);
    let qa = Addressing::new(config, true, q_offsets, strided);
    let ka = Addressing::new(config, false, k_offsets, strided * 2);
    let va = Addressing::new(config, false, k_offsets, strided * 3);
    let oa = Addressing::new(config, true, q_offsets, strided * 2);
    let layouts = StridedLayouts {
        query: qa.strides,
        key: ka.strides,
        value: va.strides,
        output: oa.strides,
    };
    let q = qa.inputs(seed, dtype);
    let k = ka.inputs(seed, dtype);
    let v = va.inputs(seed, dtype);
    let Expected {
        output: expected_out,
        lse: expected_lse,
        masked_rows,
    } = reference(&case, [qa, ka, va, oa], [&q, &k, &v]);
    let plan = attention
        .prepare(stream, case.config, layouts, case.metadata)
        .with_context(|| format!("{name}: prepare"))?;
    ensure!(
        plan.lse_elements() == expected_lse.len(),
        "{name}: incorrect LSE size"
    );

    let q_device = DeviceBuffer::from_host(stream, &q)?;
    let k_device = DeviceBuffer::from_host(stream, &k)?;
    let v_device = DeviceBuffer::from_host(stream, &v)?;
    let mut output = DeviceBuffer::from_host(stream, &vec![UNWRITTEN; oa.elements()])?;
    let mut lse = DeviceBuffer::from_host(stream, &vec![f32::NAN; expected_lse.len()])?;
    attention
        .forward(
            stream,
            &plan,
            &q_device,
            &k_device,
            &v_device,
            &mut output,
            &mut lse,
        )
        .with_context(|| format!("{name}: forward"))?;

    let mut max_output_error = 0.0_f64;
    let mut max_lse_error = 0.0_f64;
    let absolute_tol = match dtype {
        LowpDType::F16 => 0.0009,
        LowpDType::BF16 => 0.006,
    };
    let output = output.to_host_vec(stream)?;
    for row in masked_rows {
        ensure!(
            output[row.clone()].iter().all(|&bits| bits & 0x7fff == 0),
            "{name}: expected exact zero for fully masked or globally empty output row {row:?}"
        );
    }
    for (i, (&actual_bits, expected)) in output.iter().zip(expected_out).enumerate() {
        if let Some(expected) = expected {
            let actual = decode(actual_bits, dtype);
            let error = (actual - expected).abs();
            let tol = absolute_tol + absolute_tol * expected.abs();
            ensure!(
                error <= tol,
                "{name}: output[{i}] expected {expected}, got {actual}"
            );
            max_output_error = max_output_error.max(error);
        } else {
            ensure!(
                actual_bits == UNWRITTEN,
                "{name}: output padding or unused row changed at {i}"
            );
        }
    }
    for (i, (&actual, expected)) in lse
        .to_host_vec(stream)?
        .iter()
        .zip(expected_lse)
        .enumerate()
    {
        match expected {
            None => ensure!(actual.is_nan(), "{name}: unused LSE entry {i} changed"),
            Some(expected) if expected.is_infinite() => {
                ensure!(
                    f64::from(actual) == expected,
                    "{name}: LSE[{i}] expected {expected}, got {actual}"
                );
            }
            Some(expected) => {
                let error = (f64::from(actual) - expected).abs();
                ensure!(
                    error <= 0.0002,
                    "{name}: LSE[{i}] expected {expected}, got {actual}"
                );
                max_lse_error = max_lse_error.max(error);
            }
        }
    }
    println!(
        "{name}: max absolute output error {max_output_error:.3e}, LSE error {max_lse_error:.3e}"
    );
    Ok(())
}
