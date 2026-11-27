use anyhow::Result;
use cuda_core::CudaStream;
use serde_json::{Value, json};
use trainkit::kernels::flash_attention::lowp::LowpDType;

pub const WARMUP: usize = 20;
pub const ITERATIONS: usize = 100;
pub const TRIALS: usize = 5;
pub const SEED: u32 = 2026;

pub fn dtype_name(dtype: LowpDType) -> &'static str {
    match dtype {
        LowpDType::F16 => "fp16",
        LowpDType::BF16 => "bf16",
    }
}

pub fn measure(
    stream: &CudaStream,
    query_tokens: usize,
    mut operation: impl FnMut() -> Result<()>,
) -> Result<Value> {
    let start = stream.context().new_event()?;
    let end = stream.context().new_event()?;
    for _ in 0..WARMUP {
        operation()?;
    }
    stream.synchronize()?;

    let mut elapsed_ms = [0.0_f32; TRIALS];
    for trial in &mut elapsed_ms {
        start.record(stream)?;
        for _ in 0..ITERATIONS {
            operation()?;
        }
        end.record(stream)?;
        end.synchronize()?;
        *trial = start.elapsed_time(&end)?;
    }

    let means = elapsed_ms.map(|ms| ms / ITERATIONS as f32);
    let mut sorted = means;
    sorted.sort_unstable_by(f32::total_cmp);
    let median_ms = f64::from(sorted[TRIALS / 2]);
    Ok(json!({
        "cuda_event_elapsed_ms_by_trial": elapsed_ms,
        "mean_ms_per_iteration_by_trial": means,
        "min_ms": sorted[0],
        "median_ms": median_ms,
        "max_ms": sorted[TRIALS - 1],
        "query_tokens_per_second": query_tokens as f64 * 1000.0 / median_ms,
    }))
}
