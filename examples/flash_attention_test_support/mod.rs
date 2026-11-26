use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use cuda_core::CudaContext;

/// Drain owners and queued frees before Compute Sanitizer unpatches CUDA.
pub fn finish(context: &Arc<CudaContext>) -> Result<()> {
    context.synchronize()?;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Arc::strong_count(context) > 1 {
        ensure!(
            Instant::now() < deadline,
            "CUDA resources did not retire after validation"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    // Retiring stream-ordered allocations may have queued frees.
    context.synchronize()?;
    Ok(())
}
