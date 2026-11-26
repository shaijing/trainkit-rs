//! Check cache updates and RoPE against an independent CPU attention reference.

mod flash_attention_test_support;

use anyhow::{Result, ensure};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use trainkit::kernels::flash_attention::{
    cache::{
        CacheAppend, CacheAppendConfig, CacheMetadata, LowpFlashAttentionCache, PageTable,
        RotaryConfig,
    },
    lowp::{LowpConfig, LowpDType, LowpFlashAttention, StridedLayouts},
    schedule::ScheduleOptions,
};

const BATCH: usize = 2;
const QUERY_LEN: usize = 3;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const DIM: usize = 64;
const ROTARY_DIM: usize = 32;
const PAGE_SIZE: usize = 4;
const CAPACITY: usize = 16;
const PAGE_ROW_STRIDE: usize = 5;
const PAGES: [i32; 10] = [3, 0, -1, -1, -1, 4, 2, 5, -1, -1];
const KV_BATCH: [i32; 2] = [1, 0];
const QUERY_USED: [i32; 2] = [3, 2];
const KEY_USED: [i32; 2] = [7, 4];
const LEFTPAD: [i32; 2] = [3, 1];
const Q_PACKED: [i32; 3] = [0, 3, 6];
const NEW_PACKED: [i32; 3] = [0, 4, 6];
const ROTARY_POSITIONS: [i32; 2] = [5, 8];
const SENTINEL: u16 = 0x7fc1;

fn main() -> Result<()> {
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let attention = LowpFlashAttention::load(&context)?;
    let cache = LowpFlashAttentionCache::load(&context)?;
    if std::env::args().nth(1).as_deref() == Some("--bench") {
        return benchmark(&context, &stream, &attention, &cache);
    }
    for dtype in [LowpDType::F16, LowpDType::BF16] {
        run_case(&stream, &attention, &cache, dtype, false, false)?;
        run_case(&stream, &attention, &cache, dtype, false, true)?;
        run_case(&stream, &attention, &cache, dtype, true, true)?;
    }
    check_paged_zero_capacity(&stream, &attention, &cache)?;
    check_wide_append(&stream, &attention, &cache)?;
    drop(cache);
    drop(attention);
    drop(stream);
    flash_attention_test_support::finish(&context)
}

fn check_paged_zero_capacity(
    stream: &CudaStream,
    attention: &LowpFlashAttention,
    cache: &LowpFlashAttentionCache,
) -> Result<()> {
    let config = LowpConfig {
        batch_size: 1,
        max_query_len: 1,
        max_key_len: 0,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: DIM,
        dtype: LowpDType::F16,
        causal: false,
        scale: None,
        window_left: None,
        window_right: None,
        attention_chunk: 0,
        softcap: None,
    };
    let layouts = StridedLayouts {
        query: [DIM, DIM, DIM],
        key: [PAGE_SIZE * DIM, DIM, DIM],
        value: [PAGE_SIZE * DIM, DIM, DIM],
        output: [DIM, DIM, DIM],
    };
    let metadata = CacheMetadata {
        cache_batches: 1,
        page_table: Some(PageTable {
            entries: &[],
            row_stride: 0,
            page_count: 1,
            page_size: PAGE_SIZE,
        }),
        kv_batch_idx: None,
        cu_seqlens_q: None,
        seqused_q: None,
        seqused_k: None,
        leftpad_k: None,
    };
    let plan = cache.prepare_with_schedule(
        attention,
        stream,
        config,
        layouts,
        metadata,
        None,
        ScheduleOptions {
            num_splits: Some(1),
            sm_margin: 0,
        },
    )?;
    let q = DeviceBuffer::from_host(stream, &[SENTINEL; DIM])?;
    let mut k = DeviceBuffer::from_host(stream, &[SENTINEL; PAGE_SIZE * DIM])?;
    let mut v = DeviceBuffer::from_host(stream, &[SENTINEL; PAGE_SIZE * DIM])?;
    let mut out = DeviceBuffer::from_host(stream, &[SENTINEL; DIM])?;
    let mut lse = DeviceBuffer::zeroed(stream, plan.lse_elements())?;
    cache.forward(
        attention, stream, &plan, &q, &mut k, &mut v, &mut out, &mut lse, None,
    )?;
    ensure!(
        out.to_host_vec(stream)? == [0; DIM] && lse.to_host_vec(stream)? == [f32::NEG_INFINITY],
        "paged empty sequence with physical storage must yield zero output and negative-infinite LSE"
    );
    println!("paged zero-capacity logical cache with physical pages passed");
    Ok(())
}

fn check_wide_append(
    stream: &CudaStream,
    attention: &LowpFlashAttention,
    cache: &LowpFlashAttentionCache,
) -> Result<()> {
    const Q: usize = 17;
    const K: usize = 32;
    const D: usize = 256;
    let config = LowpConfig {
        batch_size: 1,
        max_query_len: Q,
        max_key_len: K,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: D,
        dtype: LowpDType::BF16,
        causal: false,
        scale: None,
        window_left: None,
        window_right: None,
        attention_chunk: 0,
        softcap: None,
    };
    let layouts = StridedLayouts {
        query: [Q * 2 * D, 2 * D, D],
        key: [K * D, D, D],
        value: [K * D, D, D],
        output: [Q * 2 * D, 2 * D, D],
    };
    let metadata = CacheMetadata {
        cache_batches: 1,
        page_table: None,
        kv_batch_idx: None,
        cu_seqlens_q: None,
        seqused_q: None,
        seqused_k: Some(&[0]),
        leftpad_k: None,
    };
    let append_config = CacheAppendConfig {
        new_key_len: 1,
        cu_seqlens_k_new: None,
        key_strides: [D; 3],
        value_strides: [D; 3],
        rotary: None,
    };
    let plan = cache.prepare(
        attention,
        stream,
        config,
        layouts,
        metadata,
        Some(append_config),
    )?;
    let q = DeviceBuffer::zeroed(stream, Q * 2 * D)?;
    let mut k = DeviceBuffer::zeroed(stream, K * D)?;
    let mut v = DeviceBuffer::zeroed(stream, K * D)?;
    let mut out = DeviceBuffer::zeroed(stream, Q * 2 * D)?;
    let mut lse = DeviceBuffer::zeroed(stream, plan.lse_elements())?;
    let one = one(LowpDType::BF16);
    let knew = DeviceBuffer::from_host(stream, &[one; D])?;
    let vnew = DeviceBuffer::from_host(stream, &[one; D])?;
    cache.forward(
        attention,
        stream,
        &plan,
        &q,
        &mut k,
        &mut v,
        &mut out,
        &mut lse,
        Some(CacheAppend {
            key: &knew,
            value: &vnew,
            rotary: None,
        }),
    )?;
    ensure!(out.to_host_vec(stream)? == vec![one; Q * 2 * D]);
    ensure!(lse.to_host_vec(stream)? == vec![0.0; Q * 2]);
    for appended in [k.to_host_vec(stream)?, v.to_host_vec(stream)?] {
        ensure!(appended[..D] == [one; D] && appended[D..].iter().all(|x| *x == 0));
    }
    println!("BF16 D256 staged-Q cache append passed");
    Ok(())
}

fn benchmark(
    context: &CudaContext,
    stream: &CudaStream,
    attention: &LowpFlashAttention,
    cache: &LowpFlashAttentionCache,
) -> Result<()> {
    const WARMUP: usize = 20;
    const ITERATIONS: usize = 100;
    const TRIALS: usize = 5;
    const PAGE_SIZE: usize = 128;
    let cfg = LowpConfig {
        batch_size: 4,
        max_query_len: 1,
        max_key_len: 4096,
        num_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        dtype: LowpDType::BF16,
        causal: true,
        scale: None,
        window_left: None,
        window_right: None,
        attention_chunk: 0,
        softcap: None,
    };
    let (batch, queries, keys, q_heads, kv_heads, dim) = (
        cfg.batch_size,
        cfg.max_query_len,
        cfg.max_key_len,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
    );
    let q_count = batch * queries * q_heads * dim;
    let kv_count = batch * keys * kv_heads * dim;
    let row_pages = keys / PAGE_SIZE;
    let page_indices: Vec<i32> = (0..batch)
        .flat_map(|b| {
            (b * row_pages..(b + 1) * row_pages)
                .rev()
                .map(|page| page as i32)
        })
        .collect();
    let lengths = vec![keys as i32; batch];
    let mut seed = 2026;
    let q = DeviceBuffer::from_host(stream, &samples(&mut seed, q_count, cfg.dtype))?;
    let mut k = DeviceBuffer::from_host(stream, &samples(&mut seed, kv_count, cfg.dtype))?;
    let mut v = DeviceBuffer::from_host(stream, &samples(&mut seed, kv_count, cfg.dtype))?;
    let mut out = DeviceBuffer::zeroed(stream, q_count)?;
    let mut lse = DeviceBuffer::zeroed(stream, batch * queries * q_heads)?;
    println!(
        "{}",
        serde_json::json!({
            "implementation": "CUDA Oxide",
            "device": context.device_name()?,
            "capability": context.compute_capability()?,
            "sm_count": context.multiprocessor_count()?,
            "dtype": "bf16", "seed": 2026, "warmup": WARMUP,
            "iterations": ITERATIONS, "trials": TRIALS,
            "timing": "CUDA events on the current stream",
        })
    );
    for paged in [false, true] {
        let k_rows = if paged { PAGE_SIZE } else { keys };
        let layouts = StridedLayouts {
            query: [queries * q_heads * dim, q_heads * dim, dim],
            key: [k_rows * kv_heads * dim, kv_heads * dim, dim],
            value: [k_rows * kv_heads * dim, kv_heads * dim, dim],
            output: [queries * q_heads * dim, q_heads * dim, dim],
        };
        let metadata = CacheMetadata {
            cache_batches: batch,
            page_table: paged.then_some(PageTable {
                entries: &page_indices,
                row_stride: row_pages,
                page_count: batch * row_pages,
                page_size: PAGE_SIZE,
            }),
            kv_batch_idx: None,
            cu_seqlens_q: None,
            seqused_q: None,
            seqused_k: Some(&lengths),
            leftpad_k: None,
        };
        let mut unsplit: Option<(Vec<u16>, Vec<f32>)> = None;
        for splits in [1, 8, 0] {
            let plan = cache.prepare_with_schedule(
                attention,
                stream,
                cfg,
                layouts,
                metadata,
                None,
                ScheduleOptions {
                    num_splits: Some(splits),
                    sm_margin: 0,
                },
            )?;
            cache.forward(
                attention, stream, &plan, &q, &mut k, &mut v, &mut out, &mut lse, None,
            )?;
            let actual = (out.to_host_vec(stream)?, lse.to_host_vec(stream)?);
            if let Some((out_ref, lse_ref)) = &unsplit {
                ensure!(
                    actual.0.iter().zip(out_ref).all(|(&a, &b)| {
                        (decode(a, cfg.dtype) - decode(b, cfg.dtype)).abs() < 0.003
                    }) && actual
                        .1
                        .iter()
                        .zip(lse_ref)
                        .all(|(&a, &b)| (a - b).abs() < 0.0002),
                    "split decode output differs from unsplit, paged={paged}, splits={splits}"
                );
            } else {
                unsplit = Some(actual);
            }
            let mut step = || {
                cache.forward(
                    attention, stream, &plan, &q, &mut k, &mut v, &mut out, &mut lse, None,
                )
            };
            for _ in 0..WARMUP {
                step()?;
            }
            stream.synchronize()?;
            let mut trials = [0.0_f32; TRIALS];
            for sample in &mut trials {
                let start = stream.record_event(Some(0))?;
                for _ in 0..ITERATIONS {
                    step()?;
                }
                let end = stream.record_event(Some(0))?;
                *sample = start.elapsed_ms(&end)? / ITERATIONS as f32;
            }
            let mut ordered = trials;
            ordered.sort_unstable_by(f32::total_cmp);
            let median = ordered[TRIALS / 2];
            println!(
                "{}",
                serde_json::json!({
                    "mode": if paged { "paged" } else { "dense" },
                    "batch": batch, "query_len": queries, "key_len": keys,
                    "q_heads": q_heads, "kv_heads": kv_heads, "head_dim": dim, "causal": true,
                    "splits": splits, "resolved_splits": plan.num_splits(),
                    "splits_per_sequence": plan.splits_per_sequence(),
                    "page_size": paged.then_some(PAGE_SIZE), "scheduler_reused": true,
                    "mean_ms_per_iteration_by_trial": trials, "median_ms": median,
                    "query_tokens_per_second": (batch * queries) as f32 * 1000.0 / median,
                })
            );
        }
    }
    Ok(())
}

fn run_case(
    stream: &CudaStream,
    attention: &LowpFlashAttention,
    cache: &LowpFlashAttentionCache,
    dtype: LowpDType,
    paged: bool,
    use_rotary: bool,
) -> Result<()> {
    let config = LowpConfig {
        batch_size: BATCH,
        max_query_len: QUERY_LEN,
        max_key_len: CAPACITY,
        num_heads: HEADS,
        num_kv_heads: KV_HEADS,
        head_dim: DIM,
        dtype,
        causal: paged,
        scale: None,
        window_left: None,
        window_right: None,
        attention_chunk: 0,
        softcap: None,
    };
    let (q_elements, k_rows) = if paged {
        (Q_PACKED[BATCH] as usize, PAGE_SIZE)
    } else {
        (BATCH * QUERY_LEN, CAPACITY)
    };
    let q_row_stride = HEADS * DIM + 8;
    let k_row_stride = KV_HEADS * DIM + 8;
    let v_row_stride = KV_HEADS * DIM + 16;
    let layouts = StridedLayouts {
        query: [QUERY_LEN * q_row_stride, q_row_stride, DIM],
        key: [k_rows * k_row_stride, k_row_stride, DIM],
        value: [k_rows * v_row_stride, v_row_stride, DIM],
        output: [QUERY_LEN * q_row_stride, q_row_stride, DIM],
    };
    let page_table = paged.then_some(PageTable {
        entries: &PAGES,
        row_stride: PAGE_ROW_STRIDE,
        page_count: 8,
        page_size: PAGE_SIZE,
    });
    let query_used = if use_rotary { QUERY_USED } else { [3, 0] };
    let metadata = CacheMetadata {
        cache_batches: BATCH,
        page_table,
        kv_batch_idx: Some(&KV_BATCH),
        cu_seqlens_q: paged.then_some(&Q_PACKED),
        seqused_q: Some(&query_used),
        seqused_k: Some(&KEY_USED),
        leftpad_k: Some(&LEFTPAD),
    };
    let rotary = use_rotary.then_some(RotaryConfig {
        dim: ROTARY_DIM,
        table_len: CAPACITY,
        interleaved: paged,
        positions: paged.then_some(&ROTARY_POSITIONS),
    });
    let new_len = 3;
    let append_config = CacheAppendConfig {
        new_key_len: new_len,
        cu_seqlens_k_new: paged.then_some(&NEW_PACKED),
        key_strides: [new_len * KV_HEADS * DIM, KV_HEADS * DIM, DIM],
        value_strides: [new_len * KV_HEADS * DIM, KV_HEADS * DIM, DIM],
        rotary,
    };
    let plan = cache.prepare(
        attention,
        stream,
        config,
        layouts,
        metadata,
        Some(append_config),
    )?;
    let rows = BATCH * CAPACITY;
    let mut seed = 0x642a_e511;
    let query = samples(&mut seed, q_elements * q_row_stride, dtype);
    let key = samples(&mut seed, rows * k_row_stride, dtype);
    let value = samples(&mut seed, rows * v_row_stride, dtype);
    let key_new = samples(&mut seed, BATCH * new_len * KV_HEADS * DIM, dtype);
    let value_new = samples(&mut seed, BATCH * new_len * KV_HEADS * DIM, dtype);
    let cos: Vec<_> = (0..CAPACITY * (ROTARY_DIM / 2))
        .map(|i| if phase(i) { 0 } else { one(dtype) })
        .collect();
    let sin: Vec<_> = (0..cos.len())
        .map(|i| if phase(i) { one(dtype) } else { 0 })
        .collect();
    let q = DeviceBuffer::from_host(stream, &query)?;
    let mut k = DeviceBuffer::from_host(stream, &key)?;
    let mut v = DeviceBuffer::from_host(stream, &value)?;
    let knew = DeviceBuffer::from_host(stream, &key_new)?;
    let vnew = DeviceBuffer::from_host(stream, &value_new)?;
    let cos = DeviceBuffer::from_host(stream, &cos)?;
    let sin = DeviceBuffer::from_host(stream, &sin)?;
    let mut out = DeviceBuffer::from_host(stream, &vec![SENTINEL; query.len()])?;
    let mut lse = DeviceBuffer::from_host(stream, &vec![f32::NAN; plan.lse_elements()])?;

    let bad_meta = CacheMetadata {
        kv_batch_idx: Some(&[0, 0]),
        seqused_q: Some(&QUERY_USED),
        seqused_k: Some(&[7, 7]),
        ..metadata
    };
    ensure!(
        cache
            .prepare(
                attention,
                stream,
                config,
                layouts,
                bad_meta,
                Some(append_config)
            )
            .is_err(),
        "overlapping cache writes must be rejected"
    );
    cache.forward(
        attention,
        stream,
        &plan,
        &q,
        &mut k,
        &mut v,
        &mut out,
        &mut lse,
        Some(CacheAppend {
            key: &knew,
            value: &vnew,
            rotary: use_rotary.then_some((&cos, &sin)),
        }),
    )?;

    let mut expected_k = key;
    let mut expected_v = value;
    let mut post_lengths = [0; BATCH];
    for batch in 0..BATCH {
        let old = KEY_USED[batch] as usize;
        let rotary_base = if paged {
            ROTARY_POSITIONS[batch] as usize
        } else {
            old
        };
        let (new_start, new_count) = if paged {
            (
                NEW_PACKED[batch] as usize,
                (NEW_PACKED[batch + 1] - NEW_PACKED[batch]) as usize,
            )
        } else {
            (batch * new_len, new_len)
        };
        let new_count = if query_used[batch] == 0 { 0 } else { new_count };
        post_lengths[batch] = (old + new_count) as i32;
        for token in 0..new_count {
            let (source_row, cache_row) =
                (new_start + token, physical_row(paged, batch, old + token));
            for head in 0..KV_HEADS {
                let source = ((source_row * KV_HEADS + head) * DIM)
                    ..((source_row * KV_HEADS + head + 1) * DIM);
                let key_source = &key_new[source.clone()];
                let dest_k = cache_row * k_row_stride + head * DIM;
                let dest_v = cache_row * v_row_stride + head * DIM;
                for c in 0..DIM {
                    expected_k[dest_k + c] = if use_rotary {
                        rotated(key_source, c, rotary_base + token, paged)
                    } else {
                        key_source[c]
                    };
                }
                expected_v[dest_v..dest_v + DIM].copy_from_slice(&value_new[source]);
            }
        }
    }
    ensure!(
        k.to_host_vec(stream)? == expected_k,
        "unexpected cache key update"
    );
    ensure!(
        v.to_host_vec(stream)? == expected_v,
        "unexpected cache value update"
    );

    for do_append in [true, false] {
        if !do_append {
            let metadata = CacheMetadata {
                seqused_k: Some(&post_lengths),
                ..metadata
            };
            let read_only = cache.prepare(attention, stream, config, layouts, metadata, None)?;
            cache.forward(
                attention, stream, &read_only, &q, &mut k, &mut v, &mut out, &mut lse, None,
            )?;
        }
        let actual = out.to_host_vec(stream)?;
        let actual_lse = lse.to_host_vec(stream)?;
        for batch in 0..BATCH {
            let q_count = query_used[batch] as usize;
            let leftpad = LEFTPAD[batch] as usize;
            let end = post_lengths[batch] as usize;
            let rotary_base = if paged {
                ROTARY_POSITIONS[batch]
            } else {
                KEY_USED[batch]
            } as usize;
            let q_start = if paged {
                Q_PACKED[batch] as usize
            } else {
                batch * QUERY_LEN
            };
            let q_extent = if paged {
                (Q_PACKED[batch + 1] - Q_PACKED[batch]) as usize
            } else {
                QUERY_LEN
            };
            for row in 0..q_extent {
                for head in 0..HEADS {
                    let out_offset = (q_start + row) * q_row_stride + head * DIM;
                    let lse_offset = if paged {
                        head * q_elements + q_start + row
                    } else {
                        (batch * HEADS + head) * QUERY_LEN + row
                    };
                    if row >= q_count {
                        ensure!(
                            actual[out_offset..out_offset + DIM]
                                .iter()
                                .all(|&x| x == SENTINEL)
                                && actual_lse[lse_offset].is_nan(),
                            "unused query row was written"
                        );
                        continue;
                    }
                    let key_head = head / (HEADS / KV_HEADS);
                    let key_end = if config.causal {
                        end - q_count + row + 1
                    } else {
                        end
                    };
                    let q_values = &query[out_offset..out_offset + DIM];
                    let q_fp64: Vec<_> = (0..DIM)
                        .map(|c| {
                            let raw = if use_rotary && do_append {
                                let pos = rotary_base + if config.causal { row } else { 0 };
                                rotated(q_values, c, pos, paged)
                            } else {
                                q_values[c]
                            };
                            decode(raw, dtype)
                        })
                        .collect();
                    let keys: Vec<_> = (leftpad..key_end)
                        .map(|k| physical_row(paged, batch, k))
                        .collect();
                    let mut weights: Vec<_> = keys
                        .iter()
                        .map(|&k| {
                            let k_start = k * k_row_stride + key_head * DIM;
                            let score = (0..DIM)
                                .map(|c| q_fp64[c] * decode(expected_k[k_start + c], dtype))
                                .sum::<f64>();
                            (score / (DIM as f64).sqrt()).exp()
                        })
                        .collect();
                    let normalizer: f64 = weights.iter().sum();
                    ensure!(
                        (f64::from(actual_lse[lse_offset]) - normalizer.ln()).abs() < 0.00002,
                        "cache LSE mismatch, {dtype:?}, batch {batch}, query {row}, head {head}"
                    );
                    for weight in &mut weights {
                        *weight /= normalizer;
                    }
                    for c in 0..DIM {
                        let expected = keys
                            .iter()
                            .zip(&weights)
                            .map(|(&k, weight)| {
                                weight
                                    * decode(
                                        expected_v[k * v_row_stride + key_head * DIM + c],
                                        dtype,
                                    )
                            })
                            .sum::<f64>();
                        let observed = decode(actual[out_offset + c], dtype);
                        ensure!(
                            (expected - observed).abs() < 0.007,
                            "cache output mismatch, {dtype:?}, batch {batch}, query {row}, head {head}, channel {c}: expected {expected}, actual {observed}"
                        );
                    }
                }
            }
        }
    }
    println!(
        "{dtype:?} paged={paged} rotary={use_rotary}: append, cache contents, output and LSE passed"
    );
    Ok(())
}

fn physical_row(paged: bool, query_batch: usize, token: usize) -> usize {
    let cache_batch = KV_BATCH[query_batch] as usize;
    if paged {
        let page = PAGES[cache_batch * PAGE_ROW_STRIDE + token / PAGE_SIZE] as usize;
        page * PAGE_SIZE + token % PAGE_SIZE
    } else {
        cache_batch * CAPACITY + token
    }
}

fn phase(index: usize) -> bool {
    (index + index / (ROTARY_DIM / 2)) % 3 == 1
}

fn rotated(values: &[u16], channel: usize, position: usize, interleaved: bool) -> u16 {
    if channel >= ROTARY_DIM {
        return values[channel];
    }
    let half = ROTARY_DIM / 2;
    let (pair, dim, second) = if interleaved {
        (channel ^ 1, channel / 2, channel % 2 != 0)
    } else {
        (
            (channel + half) % ROTARY_DIM,
            channel % half,
            channel >= half,
        )
    };
    if phase(position * half + dim) {
        values[pair] ^ if second { 0 } else { 0x8000 }
    } else {
        values[channel]
    }
}

fn one(dtype: LowpDType) -> u16 {
    match dtype {
        LowpDType::F16 => 0x3c00,
        LowpDType::BF16 => 0x3f80,
    }
}

fn samples(seed: &mut u32, count: usize, dtype: LowpDType) -> Vec<u16> {
    let exp_step = match dtype {
        LowpDType::F16 => 0x0400,
        LowpDType::BF16 => 0x0080,
    };
    (0..count)
        .map(|_| {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let magnitude = ((*seed >> 29) % 3) as u16;
            let sign = ((*seed >> 12) as u16) & 0x8000;
            (one(dtype) - magnitude * exp_step) | sign
        })
        .collect()
}

fn decode(bits: u16, dtype: LowpDType) -> f64 {
    match dtype {
        LowpDType::BF16 => f64::from(f32::from_bits(u32::from(bits) << 16)),
        LowpDType::F16 => {
            let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
            let mantissa = f64::from(bits & 1023);
            let exp = i32::from((bits >> 10) & 31);
            sign * match exp {
                0 => mantissa * 2.0_f64.powi(-24),
                31 if mantissa == 0.0 => f64::INFINITY,
                31 => f64::NAN,
                _ => (1.0 + mantissa / 1024.0) * 2.0_f64.powi(exp - 15),
            }
        }
    }
}
