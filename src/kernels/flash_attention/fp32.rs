//! Dense FP32 FlashAttention forward for contiguous [batch, sequence, heads, head_dim] buffers.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer, LaunchConfig3D, completion};

use super::fp32_kernel::kernels;

#[derive(Clone, Copy, Debug)]
pub struct FlashAttentionConfig {
    pub batch_size: usize,
    pub query_len: usize,
    pub key_len: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Aligns the bottom-right corner of the causal mask when lengths differ.
    pub causal: bool,
    /// Defaults to 1 / sqrt(head_dim).
    pub scale: Option<f32>,
}

#[derive(Debug)]
pub struct FlashAttention {
    module: kernels::LoadedModule,
}

impl FlashAttention {
    /// Loads the embedded device module built by `cargo oxide`.
    pub fn load(context: &Arc<CudaContext>) -> Result<Self> {
        // SAFETY: the package bundle is produced from this crate's cuda_module
        // by cargo oxide, using the kernel ABI and launch contract below.
        let module = unsafe { kernels::load(context)? };
        Ok(Self { module })
    }

    /// Enqueues forward attention on `stream`.
    ///
    /// Query and output are [batch_size, query_len, num_heads, head_dim].
    /// Key and value are [batch_size, key_len, num_kv_heads, head_dim].
    /// Head dimensions from 1 through 256 are supported. Consecutive groups of
    /// query heads share KV heads. Empty KV and fully masked rows yield zeros.
    pub fn forward(
        &self,
        stream: &CudaStream,
        query: &DeviceBuffer<f32>,
        key: &DeviceBuffer<f32>,
        value: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        config: FlashAttentionConfig,
    ) -> Result<()> {
        let FlashAttentionConfig {
            batch_size,
            query_len,
            key_len,
            num_heads,
            num_kv_heads,
            head_dim,
            causal,
            scale,
        } = config;
        ensure!((1..=256).contains(&head_dim), "head_dim must be in 1..=256");
        ensure!(
            num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0,
            "num_heads must be a positive multiple of num_kv_heads"
        );
        let scale = scale.unwrap_or_else(|| (head_dim as f32).sqrt().recip());
        ensure!(scale.is_finite(), "attention scale must be finite");

        let query_elements = elements([batch_size, query_len, num_heads, head_dim])?;
        let kv_elements = elements([batch_size, key_len, num_kv_heads, head_dim])?;
        ensure!(
            query.len() == query_elements,
            "incorrect query buffer length"
        );
        ensure!(key.len() == kv_elements, "incorrect key buffer length");
        ensure!(value.len() == kv_elements, "incorrect value buffer length");
        ensure!(
            output.len() == query_elements,
            "incorrect output buffer length"
        );
        ensure!(
            [query, key, value, &*output]
                .iter()
                .all(|buffer| { buffer.context().as_ref() == stream.context().as_ref() })
                && self.module.as_cuda_module().context().as_ref() == stream.context().as_ref(),
            "attention module, stream and buffers must share a CUDA context"
        );
        if query_elements == 0 {
            return Ok(());
        }
        if kv_elements == 0 {
            return Ok(output.zero_async(stream)?);
        }
        ensure!(
            [query, key, value]
                .iter()
                .all(|input| input.storage().allocation_id() != output.storage().allocation_id()),
            "output must have storage separate from query, key and value"
        );
        let query_len = u32::try_from(query_len).context("query_len exceeds u32")?;
        let key_len = u32::try_from(key_len).context("key_len exceeds u32")?;
        ensure!(
            batch_size <= u16::MAX as usize && num_heads <= u16::MAX as usize,
            "batch_size and num_heads exceed the CUDA grid dimension limit"
        );
        let launch = self
            .module
            .prepare_flash_attention_f32(LaunchConfig3D::new(
                (query_len.div_ceil(4), num_heads as u32, batch_size as u32),
                (128, 1, 1),
                0,
            ))?;

        let leases = [
            query.storage().acquire(stream, false, false)?,
            key.storage().acquire(stream, false, false)?,
            value.storage().acquire(stream, false, false)?,
            output.storage().acquire(stream, true, false)?,
        ];
        // SAFETY: the prepared launch fixes the block shape. The dense lengths
        // and head grouping above cover all indices, and output storage is
        // disjoint from the inputs. Leases retain allocations through completion.
        let submitted = unsafe {
            self.module.flash_attention_f32(
                stream,
                &launch,
                query.cu_deviceptr() as *const f32,
                key.cu_deviceptr() as *const f32,
                value.cu_deviceptr() as *const f32,
                output.cu_deviceptr() as *mut f32,
                query_len,
                key_len,
                num_heads as u32,
                num_kv_heads as u32,
                head_dim as u32,
                scale,
                u32::from(causal),
            )
        };

        // Retire every lease even if the driver reports an earlier asynchronous error.
        let mut retained = completion::retain_until_complete(self.module.clone(), stream);
        for lease in leases {
            retained = retained.and(lease.retain_until_complete(stream));
        }
        submitted?;
        retained?;
        Ok(())
    }
}

fn elements(shape: [usize; 4]) -> Result<usize> {
    shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .context("attention buffer size overflows usize")
}
