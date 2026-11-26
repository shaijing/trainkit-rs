//! Split-KV, persistent scheduler, metadata reuse and standalone combine regression.

mod flash_attention_test_support;

use anyhow::{Result, ensure};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use trainkit::kernels::flash_attention::{
    lowp::{LowpConfig, LowpDType, LowpFlashAttention, SequenceMetadata, StridedLayouts},
    schedule::{AttentionCombine, CombineConfig, CombineOutput, ScheduleOptions},
};

fn main() -> Result<()> {
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let attn = LowpFlashAttention::load(&context)?;
    let combine = AttentionCombine::load(&context)?;

    let decode = LowpConfig {
        batch_size: 2,
        max_query_len: 1,
        max_key_len: 4099,
        num_heads: 16,
        num_kv_heads: 2,
        head_dim: 64,
        dtype: LowpDType::F16,
        causal: false,
        scale: Some(1.0),
        window_left: None,
        window_right: None,
        attention_chunk: 0,
        softcap: None,
    };

    for (name, splits) in [("single", Some(1)), ("8-way", Some(8)), ("auto", None)] {
        let count = integrated(
            &attn,
            &stream,
            Case {
                name,
                config: decode,
                metadata: SequenceMetadata::default(),
                splits,
                persistent: false,
                dynamic: false,
            },
        )?;
        if splits.is_none() {
            ensure!(
                count > 1,
                "automatic decode should choose multiple splits on SM89"
            );
        }
    }
    integrated(
        &attn,
        &stream,
        Case {
            name: "empty trailing splits",
            config: LowpConfig {
                max_key_len: 113,
                ..decode
            },
            metadata: SequenceMetadata::default(),
            splits: Some(256),
            persistent: false,
            dynamic: false,
        },
    )?;
    for (name, splits) in [
        ("dense causal persistent with tail head chunk", 1),
        ("dense causal persistent split", 2),
    ] {
        integrated(
            &attn,
            &stream,
            Case {
                name,
                config: LowpConfig {
                    batch_size: 2,
                    max_query_len: 139,
                    max_key_len: 131,
                    num_heads: 18,
                    num_kv_heads: 18,
                    head_dim: 96,
                    causal: true,
                    dtype: LowpDType::BF16,
                    ..decode
                },
                metadata: SequenceMetadata::default(),
                splits: Some(splits),
                persistent: true,
                dynamic: false,
            },
        )?;
    }
    integrated(
        &attn,
        &stream,
        Case {
            name: "D192 local staged Q with single-stage K/V reuse",
            config: LowpConfig {
                max_query_len: 137,
                max_key_len: 133,
                num_heads: 4,
                head_dim: 192,
                dtype: LowpDType::BF16,
                window_left: Some(56),
                window_right: Some(9),
                ..decode
            },
            metadata: SequenceMetadata::default(),
            splits: Some(1),
            persistent: false,
            dynamic: false,
        },
    )?;
    integrated(
        &attn,
        &stream,
        Case {
            name: "packed causal variable splits sorted by batch length",
            config: LowpConfig {
                batch_size: 4,
                max_query_len: 9,
                max_key_len: 3500,
                num_heads: 8,
                num_kv_heads: 2,
                head_dim: 64,
                causal: true,
                dtype: LowpDType::BF16,
                ..decode
            },
            metadata: SequenceMetadata {
                cu_seqlens_q: Some(&[0, 2, 3, 3, 12]),
                cu_seqlens_k: Some(&[0, 39, 3539, 3555, 3760]),
                leftpad_k: Some(&[1, 3, 0, 5]),
                ..Default::default()
            },
            splits: Some(8),
            persistent: true,
            dynamic: true,
        },
    )?;
    standalone(&combine, &stream)?;
    drop(combine);
    drop(attn);
    drop(stream);
    flash_attention_test_support::finish(&context)
}

struct Case<'a> {
    name: &'a str,
    config: LowpConfig,
    metadata: SequenceMetadata<'a>,
    splits: Option<u32>,
    persistent: bool,
    dynamic: bool,
}

fn encoded_unit(dtype: LowpDType) -> u16 {
    match dtype {
        LowpDType::F16 => 0x3c00,
        LowpDType::BF16 => 0x3f80,
    }
}

fn decoded(bits: u16, dtype: LowpDType) -> f32 {
    if dtype == LowpDType::BF16 {
        return f32::from_bits(u32::from(bits) << 16);
    }
    let exp = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023) / 1024.0;
    let magnitude = match exp {
        0 => fraction * 2.0_f32.powi(-14),
        31 => f32::INFINITY,
        _ => (1.0 + fraction) * 2.0_f32.powi(exp - 15),
    };
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

fn physical_extent(cu: Option<&[i32]>, batch: usize, max_len: usize) -> usize {
    cu.map_or(batch * max_len, |offsets| *offsets.last().unwrap() as usize)
}

fn seq(cu: Option<&[i32]>, batch: usize, max_len: usize) -> (usize, usize) {
    cu.map_or((batch * max_len, max_len), |offsets| {
        (
            offsets[batch] as usize,
            (offsets[batch + 1] - offsets[batch]) as usize,
        )
    })
}

fn key_logit(token: usize, head: usize) -> f64 {
    let phase = (token + head * 11) % 7;
    if phase < 2 {
        -1.0
    } else if phase < 4 {
        1.0
    } else {
        0.0
    }
}

fn token_value(token: usize, head: usize, col_mod: usize) -> bool {
    (token + 3 * head + col_mod * 7) % 23 < 9
}

fn integrated(attention: &LowpFlashAttention, stream: &CudaStream, case: Case<'_>) -> Result<u32> {
    let Case {
        name,
        config,
        metadata,
        splits,
        persistent,
        dynamic,
    } = case;
    let LowpConfig {
        batch_size: batch,
        max_query_len: sq,
        max_key_len: sk,
        num_heads: heads,
        num_kv_heads: kv_heads,
        head_dim: dim,
        dtype,
        causal,
        window_left,
        window_right,
        ..
    } = config;
    let q_extent = physical_extent(metadata.cu_seqlens_q, batch, sq);
    let k_extent = physical_extent(metadata.cu_seqlens_k, batch, sk);
    let unit = encoded_unit(dtype);
    let mut q = vec![0_u16; q_extent * heads * dim];
    let mut k = vec![0_u16; k_extent * kv_heads * dim];
    let mut v = vec![0_u16; k.len()];
    for row in q.chunks_exact_mut(dim) {
        row[0] = unit;
    }
    for token in 0..k_extent {
        for head in 0..kv_heads {
            let idx = (token * kv_heads + head) * dim;
            k[idx] = match key_logit(token, head) {
                -1.0 => unit | 0x8000,
                1.0 => unit,
                _ => 0,
            };
            for col in 0..dim {
                v[idx + col] = if token_value(token, head, col % 3) {
                    unit
                } else {
                    0
                };
            }
        }
    }
    let q_rows = q.len() / dim;
    let q = DeviceBuffer::from_host(stream, &q)?;
    let k = DeviceBuffer::from_host(stream, &k)?;
    let v = DeviceBuffer::from_host(stream, &v)?;
    let mut o = DeviceBuffer::zeroed(stream, q.len())?;
    let mut lse = DeviceBuffer::zeroed(stream, q_rows)?;

    let q_strides = [sq * heads * dim, heads * dim, dim];
    let kv_strides = [sk * kv_heads * dim, kv_heads * dim, dim];
    let layouts = StridedLayouts {
        query: q_strides,
        key: kv_strides,
        value: kv_strides,
        output: q_strides,
    };
    let plan = attention.prepare_with_schedule(
        stream,
        config,
        layouts,
        metadata,
        ScheduleOptions {
            num_splits: splits,
            sm_margin: 2,
        },
    )?;
    let scheduler = plan.scheduler_metadata();
    let configured_splits = scheduler.num_splits();
    ensure!(
        scheduler.uses_persistent_scheduler() == persistent,
        "{name}: wrong scheduler"
    );
    if let Some(splits) = splits {
        ensure!(configured_splits == splits, "{name}: wrong split count");
    }
    let effective = scheduler.splits_per_sequence();
    if dynamic {
        ensure!(
            effective.iter().any(|&n| n > 1) && effective.contains(&1),
            "{name}: expected mixed split counts, got {effective:?}"
        );
    } else {
        ensure!(
            effective.iter().all(|&n| n == configured_splits),
            "{name}: unexpected dynamic split counts"
        );
    }

    let partials = if let Some([o_count, lse_count]) = scheduler.partial_elements() {
        let mut partial_o = DeviceBuffer::zeroed(stream, o_count)?;
        let mut partial_lse = DeviceBuffer::zeroed(stream, lse_count)?;
        attention.forward_with_partials(
            stream,
            &plan,
            &q,
            &k,
            &v,
            &mut o,
            &mut lse,
            &mut partial_o,
            &mut partial_lse,
        )?;
        Some((
            partial_o.to_host_vec(stream)?,
            partial_lse.to_host_vec(stream)?,
        ))
    } else {
        attention.forward(stream, &plan, &q, &k, &v, &mut o, &mut lse)?;
        None
    };
    let actual_o = o.to_host_vec(stream)?;
    let actual_lse = lse.to_host_vec(stream)?;
    // Reusing the plan resets the persistent work counter. Consecutive calls
    // on the same stream must also retire split scratch in enqueue order.
    attention.forward(stream, &plan, &q, &k, &v, &mut o, &mut lse)?;
    attention.forward(stream, &plan, &q, &k, &v, &mut o, &mut lse)?;
    ensure!(
        o.to_host_vec(stream)? == actual_o,
        "{name}: scheduled output changed on reuse"
    );
    ensure!(
        lse.to_host_vec(stream)? == actual_lse,
        "{name}: scheduled LSE changed on reuse"
    );

    let mut max_o = 0.0_f64;
    let mut max_lse = 0.0_f64;
    for b in 0..batch {
        let (q_first, q_len) = seq(metadata.cu_seqlens_q, b, sq);
        let (k_begin, physical_k) = seq(metadata.cu_seqlens_k, b, sk);
        let leftpad = metadata.leftpad_k.map_or(0, |pad| pad[b] as usize);
        let k_first = k_begin + leftpad;
        let k_len = physical_k - leftpad;
        for row in 0..q_len {
            let center = row as i64 + k_len as i64 - q_len as i64;
            let first =
                window_left.map_or(0, |width| (center - width as i64).clamp(0, k_len as i64));
            let last = if causal { Some(0) } else { window_right }.map_or(k_len as i64, |width| {
                (center + width as i64 + 1).clamp(first, k_len as i64)
            });
            let visible = (last - first) as usize;
            for head in 0..heads {
                let kv_head = head / (heads / kv_heads);
                let (mut sum, mut numerator) = (0.0, [0.0; 3]);
                for token in k_first + first as usize..k_first + last as usize {
                    let weight = key_logit(token, kv_head).exp();
                    sum += weight;
                    for (col_mod, acc) in numerator.iter_mut().enumerate() {
                        if token_value(token, kv_head, col_mod) {
                            *acc += weight;
                        }
                    }
                }
                let o_idx = ((q_first + row) * heads + head) * dim;
                let lse_idx = if metadata.cu_seqlens_q.is_some() {
                    head * q_extent + q_first + row
                } else {
                    (b * heads + head) * sq + row
                };
                let got_lse = actual_lse[lse_idx];
                if let Some((partial_o, partial_lse)) = &partials {
                    let split_rows =
                        (0..effective[b] as usize).map(|split| split * q_rows + lse_idx);
                    if visible == 0 {
                        for split_row in split_rows {
                            ensure!(
                                partial_lse[split_row] == f32::NEG_INFINITY,
                                "{name}: invalid fully masked partial LSE"
                            );
                            ensure!(
                                partial_o[split_row * dim..(split_row + 1) * dim]
                                    .iter()
                                    .all(|&x| x == 0.0),
                                "{name}: nonzero fully masked partial"
                            );
                        }
                    } else {
                        let max = split_rows
                            .clone()
                            .map(|split_row| f64::from(partial_lse[split_row]))
                            .fold(f64::NEG_INFINITY, f64::max);
                        let mut sum = 0.0;
                        let mut nums = [0.0; 3];
                        for split_row in split_rows {
                            let x = f64::from(partial_lse[split_row]);
                            if x == f64::NEG_INFINITY {
                                ensure!(
                                    partial_o[split_row * dim..(split_row + 1) * dim]
                                        .iter()
                                        .all(|&x| x == 0.0),
                                    "{name}: nonzero empty partial"
                                );
                                continue;
                            }
                            let weight = (x - max).exp();
                            sum += weight;
                            for (col, acc) in nums.iter_mut().enumerate() {
                                *acc += weight * f64::from(partial_o[split_row * dim + col]);
                            }
                        }
                        ensure!(
                            (max + sum.ln() - f64::from(got_lse)).abs() <= 2e-6,
                            "{name}: copied split LSEs do not reconstruct final LSE"
                        );
                        let round_tolerance = if dtype == LowpDType::F16 { 3e-4 } else { 2e-3 };
                        for (col, acc) in nums.into_iter().enumerate() {
                            let got = f64::from(decoded(actual_o[o_idx + col], dtype));
                            ensure!(
                                (acc / sum - got).abs() <= round_tolerance,
                                "{name}: copied split outputs do not reconstruct final output"
                            );
                        }
                    }
                }
                if visible == 0 {
                    ensure!(
                        got_lse == f32::NEG_INFINITY,
                        "{name}: fully masked LSE is {got_lse}"
                    );
                    ensure!(
                        actual_o[o_idx..o_idx + dim].iter().all(|&x| x == 0),
                        "{name}: fully masked output must be zero"
                    );
                } else {
                    ensure!(
                        got_lse.is_finite(),
                        "{name}: nonfinite LSE for a visible row"
                    );
                    max_lse = max_lse.max((f64::from(got_lse) - sum.ln()).abs());
                    for col in 0..dim {
                        let got = decoded(actual_o[o_idx + col], dtype);
                        ensure!(
                            got.is_finite(),
                            "{name}: nonfinite output for a visible row"
                        );
                        max_o = max_o.max((f64::from(got) - numerator[col % 3] / sum).abs());
                    }
                }
            }
        }
    }
    let tolerance = match dtype {
        LowpDType::F16 => 6e-4,
        LowpDType::BF16 => 4e-3,
    };
    ensure!(
        max_o <= tolerance && max_lse <= 1e-5,
        "{name}: output error {max_o:e}, LSE error {max_lse:e}"
    );
    println!(
        "{name}: splits {configured_splits} effective {effective:?}, persistent {persistent}, max output error {max_o:.3e}, LSE {max_lse:.3e}"
    );
    Ok(configured_splits)
}

fn standalone(combine: &AttentionCombine, stream: &CudaStream) -> Result<()> {
    const SPLITS: usize = 4;
    const BATCH: usize = 2;
    const Q: usize = 3;
    const HEADS: usize = 2;
    const DIM: usize = 7;
    let o_strides = [173, 80, 23, 10];
    let lse_strides = [27, 13, 1, 5];
    let output_strides = [83, 24, 9];
    let mut partial_o = vec![f32::NAN; SPLITS * o_strides[0]];
    let mut partial_lse = vec![f32::NAN; SPLITS * lse_strides[0]];
    let mut expected_o = vec![f64::NAN; BATCH * output_strides[0]];
    let mut expected_lse = vec![f64::NEG_INFINITY; BATCH * HEADS * Q];

    for b in 0..BATCH {
        for h in 0..HEADS {
            for row in 0..Q {
                let coord = (b * HEADS + h) * Q + row;
                let baseline = if coord % 2 == 0 { -550.0_f32 } else { 650.0 };
                let mut numerator = [0.0_f64; DIM];
                let mut denominator = 0.0;
                for split in 0..SPLITS {
                    let li = split * lse_strides[0] + b * lse_strides[1] + row + h * lse_strides[3];
                    let present = coord % 4 != 0 && split != 2;
                    partial_lse[li] = if present {
                        baseline + split as f32
                    } else {
                        f32::NEG_INFINITY
                    };
                    if present {
                        let weight = (split as f64).exp();
                        denominator += weight;
                        let oi = split * o_strides[0]
                            + b * o_strides[1]
                            + row * o_strides[2]
                            + h * o_strides[3];
                        for (d, num) in numerator.iter_mut().enumerate() {
                            let value = (split + coord + d) as f32 / 64.0;
                            partial_o[oi + d] = value;
                            *num += f64::from(value) * weight;
                        }
                    }
                }
                let oi = b * output_strides[0] + row * output_strides[1] + h * output_strides[2];
                if denominator != 0.0 {
                    expected_lse[coord] = f64::from(baseline) + denominator.ln();
                    for d in 0..DIM {
                        expected_o[oi + d] = numerator[d] / denominator;
                    }
                } else {
                    expected_o[oi..oi + DIM].fill(0.0);
                }
            }
        }
    }

    let config = CombineConfig {
        num_splits: SPLITS,
        batch_size: BATCH,
        query_len: Q,
        num_heads: HEADS,
        head_dim: DIM,
        partial_output_strides: o_strides,
        partial_lse_strides: lse_strides,
        output_strides,
    };
    let partial_o = DeviceBuffer::from_host(stream, &partial_o)?;
    let partial_lse = DeviceBuffer::from_host(stream, &partial_lse)?;
    let mut lse = DeviceBuffer::zeroed(stream, expected_lse.len())?;
    let mut out32 = DeviceBuffer::from_host(stream, &vec![-9.0_f32; expected_o.len()])?;
    combine.combine(
        stream,
        &partial_o,
        &partial_lse,
        CombineOutput::F32(&mut out32),
        &mut lse,
        config,
    )?;
    let out32 = out32.to_host_vec(stream)?;
    let stats = lse.to_host_vec(stream)?;
    for (&got, want) in stats.iter().zip(expected_lse) {
        ensure!(
            f64::from(got) == want || (f64::from(got) - want).abs() <= 4e-5,
            "combine LSE {got} != {want}"
        );
    }
    for (&got, &want) in out32.iter().zip(&expected_o) {
        if want.is_nan() {
            ensure!(got == -9.0, "combine overwrote stride padding");
        } else {
            ensure!(
                (f64::from(got) - want).abs() <= 2e-7,
                "combine output {got} != {want}"
            );
        }
    }
    for dtype in [LowpDType::F16, LowpDType::BF16] {
        let tolerance = match dtype {
            LowpDType::F16 => 2e-4,
            LowpDType::BF16 => 1e-3,
        };
        let mut lowp = DeviceBuffer::from_host(stream, &vec![0x7fff_u16; expected_o.len()])?;
        combine.combine(
            stream,
            &partial_o,
            &partial_lse,
            CombineOutput::Lowp {
                buffer: &mut lowp,
                dtype,
            },
            &mut lse,
            config,
        )?;
        for (&got, &want) in lowp.to_host_vec(stream)?.iter().zip(&expected_o) {
            if want.is_nan() {
                ensure!(got == 0x7fff, "combine overwrote stride padding");
            } else {
                ensure!(
                    (f64::from(decoded(got, dtype)) - want).abs() <= tolerance,
                    "combine {dtype:?} output {got:x} != {want}"
                );
            }
        }
    }
    println!(
        "standalone strided FP32/FP16/BF16 combine: head dim 7, empty splits and fully masked rows passed"
    );
    Ok(())
}
