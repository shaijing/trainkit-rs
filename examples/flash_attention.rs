use anyhow::{Result, ensure};
use cuda_core::{CudaContext, DeviceBuffer};
use trainkit::kernels::flash_attention::{FlashAttention, FlashAttentionConfig};

fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let attention = FlashAttention::load(&ctx)?;
    let mut seed = 0xdecafbad_u32;

    let base = FlashAttentionConfig {
        batch_size: 2,
        query_len: 65,
        key_len: 129,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        causal: false,
        scale: None,
    };
    let cases = [
        ("dense GQA", base),
        (
            "causal, more keys than queries",
            FlashAttentionConfig {
                causal: true,
                scale: Some(4.0),
                ..base
            },
        ),
        (
            "causal, fully masked query prefix",
            FlashAttentionConfig {
                query_len: 131,
                key_len: 67,
                causal: true,
                ..base
            },
        ),
        (
            "causal self-attention",
            FlashAttentionConfig {
                batch_size: 1,
                query_len: 5,
                key_len: 5,
                num_heads: 2,
                num_kv_heads: 2,
                head_dim: 32,
                causal: true,
                ..base
            },
        ),
        (
            "non-aligned head dimension",
            FlashAttentionConfig {
                batch_size: 1,
                query_len: 7,
                key_len: 9,
                head_dim: 33,
                ..base
            },
        ),
        (
            "maximum head dimension",
            FlashAttentionConfig {
                batch_size: 1,
                query_len: 3,
                key_len: 17,
                head_dim: 256,
                ..base
            },
        ),
        ("empty KV", FlashAttentionConfig { key_len: 0, ..base }),
        (
            "empty query",
            FlashAttentionConfig {
                query_len: 0,
                ..base
            },
        ),
    ];

    for (name, config) in cases {
        let query_elements =
            config.batch_size * config.query_len * config.num_heads * config.head_dim;
        let kv_elements =
            config.batch_size * config.key_len * config.num_kv_heads * config.head_dim;
        let q = random_values(&mut seed, query_elements);
        let k = random_values(&mut seed, kv_elements);
        let v = random_values(&mut seed, kv_elements);
        let expected = reference(&q, &k, &v, &config);

        let q_device = DeviceBuffer::from_host(&stream, &q)?;
        let k_device = DeviceBuffer::from_host(&stream, &k)?;
        let v_device = DeviceBuffer::from_host(&stream, &v)?;
        // A sentinel makes missed stores visible, including in completely masked rows.
        let mut output = DeviceBuffer::from_host(&stream, &vec![f32::NAN; query_elements])?;
        let masked_rows = if config.key_len == 0 {
            config.query_len
        } else if config.causal {
            config.query_len.saturating_sub(config.key_len)
        } else {
            0
        };
        let row_elements = config.num_heads * config.head_dim;
        let batch_elements = config.query_len * row_elements;
        attention.forward(
            &stream,
            &q_device,
            &k_device,
            &v_device,
            &mut output,
            config,
        )?;
        let output = output.to_host_vec(&stream)?;

        if masked_rows > 0 {
            for batch in output.chunks_exact(batch_elements) {
                ensure!(
                    batch[..masked_rows * row_elements]
                        .iter()
                        .all(|&x| x == 0.0),
                    "{name}: fully masked query rows must be zero"
                );
            }
        }
        let mut max_error = 0.0_f64;
        for (index, (&actual, &expected)) in output.iter().zip(&expected).enumerate() {
            let error = (f64::from(actual) - expected).abs();
            ensure!(
                error <= 3e-5 + 3e-5 * expected.abs(),
                "{name}, element {index}: expected {expected}, got {actual}"
            );
            max_error = max_error.max(error);
        }
        println!("{name}: max absolute error {max_error:.3e}");
    }
    Ok(())
}

fn random_values(seed: &mut u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*seed >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

// Independent dense FP64 reference. Materializing the scores for one row makes
// it possible to compute softmax in separate max, exp and summation passes.
fn reference(q: &[f32], k: &[f32], v: &[f32], config: &FlashAttentionConfig) -> Vec<f64> {
    let FlashAttentionConfig {
        batch_size,
        query_len,
        key_len,
        num_heads,
        num_kv_heads,
        head_dim,
        causal,
        scale,
    } = *config;
    let scale = scale.map_or_else(|| (head_dim as f64).sqrt().recip(), f64::from);
    let mut output = vec![0.0; q.len()];
    let mut scores = Vec::with_capacity(key_len);

    for batch in 0..batch_size {
        for query in 0..query_len {
            let visible = if causal {
                (key_len + query + 1).saturating_sub(query_len)
            } else {
                key_len
            };
            if visible == 0 {
                continue;
            }
            for head in 0..num_heads {
                let kv_head = head / (num_heads / num_kv_heads);
                let q_offset = ((batch * query_len + query) * num_heads + head) * head_dim;
                let kv_offset = (batch * key_len * num_kv_heads + kv_head) * head_dim;
                let kv_stride = num_kv_heads * head_dim;
                let q_row = &q[q_offset..q_offset + head_dim];
                scores.clear();
                scores.extend((0..visible).map(|key| {
                    let offset = kv_offset + key * kv_stride;
                    let k_row = &k[offset..offset + head_dim];
                    q_row
                        .iter()
                        .zip(k_row)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * scale
                }));

                let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                }
                let denominator = scores.iter().sum::<f64>();
                let out_row = &mut output[q_offset..q_offset + head_dim];
                for (key, score) in scores.iter().enumerate() {
                    let offset = kv_offset + key * kv_stride;
                    let weight = score / denominator;
                    for (out, &value) in out_row.iter_mut().zip(&v[offset..offset + head_dim]) {
                        *out += weight * f64::from(value);
                    }
                }
            }
        }
    }
    output
}
