//! Embedding lookup and reduction over bags of indices.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor, nn, no_grad_guard};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(i64)]
pub enum EmbeddingBagMode {
    Sum = 0,
    #[default]
    Mean = 1,
    Max = 2,
}

#[derive(Debug, Clone, Copy)]
pub struct EmbeddingBagConfig {
    pub mode: EmbeddingBagMode,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub sparse: bool,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
}

impl Default for EmbeddingBagConfig {
    fn default() -> Self {
        Self {
            mode: EmbeddingBagMode::Mean,
            max_norm: None,
            norm_type: 2.0,
            scale_grad_by_freq: false,
            sparse: false,
            include_last_offset: false,
            padding_idx: None,
        }
    }
}

#[derive(Debug)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    config: EmbeddingBagConfig,
}

impl EmbeddingBag {
    pub fn new(
        path: &nn::Path<'_>,
        num_embeddings: i64,
        embedding_dim: i64,
        mut config: EmbeddingBagConfig,
    ) -> Result<Self> {
        ensure!(
            num_embeddings > 0 && embedding_dim > 0,
            "embedding dimensions must be positive"
        );
        if let Some(index) = config.padding_idx {
            ensure!(
                (-num_embeddings..num_embeddings).contains(&index),
                "padding index out of bounds"
            );
            config.padding_idx = Some(index.rem_euclid(num_embeddings));
        }
        ensure!(
            config
                .max_norm
                .is_none_or(|norm| norm.is_finite() && norm >= 0.0),
            "invalid embedding max_norm"
        );
        ensure!(
            config.mode != EmbeddingBagMode::Max || (!config.sparse && !config.scale_grad_by_freq),
            "EmbeddingBag max mode cannot use sparse gradients or scale_grad_by_freq"
        );
        let weight = path.f_var(
            "weight",
            &[num_embeddings, embedding_dim],
            nn::Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            },
        )?;
        if let Some(index) = config.padding_idx {
            let _guard = no_grad_guard();
            let _ = weight.f_get(index)?.f_zero_()?;
        }
        Ok(Self { weight, config })
    }

    /// Pass offsets for a flat index tensor. A rank-two input represents one
    /// fixed-length bag per row and takes no offsets.
    pub fn f_forward(
        &self,
        indices: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
    ) -> Result<Tensor> {
        ensure!(
            matches!(indices.f_kind()?, Kind::Int | Kind::Int64),
            "indices must be int32 or int64"
        );
        ensure!(
            per_sample_weights.is_none_or(|weights| {
                self.config.mode == EmbeddingBagMode::Sum && weights.size() == indices.size()
            }),
            "per-sample weights require sum mode and the index shape"
        );
        let flat_weights = per_sample_weights
            .map(|weights| weights.f_reshape([-1]))
            .transpose()?;
        let (flat, offsets, include_last_offset) = match (indices.dim(), offsets) {
            (1, Some(offsets)) => (
                indices.shallow_clone(),
                offsets.shallow_clone(),
                self.config.include_last_offset,
            ),
            (2, None) => {
                let (bags, width) = indices.size2()?;
                let offsets = Tensor::f_arange(bags, (indices.f_kind()?, indices.device()))?
                    .f_mul_scalar(width)?;
                (indices.f_reshape([-1])?, offsets, false)
            }
            _ => anyhow::bail!(
                "EmbeddingBag requires flat indices with offsets or rank-two indices without offsets"
            ),
        };
        if let Some(max_norm) = self.config.max_norm {
            let _guard = no_grad_guard();
            let _ = self.weight.shallow_clone().f_embedding_renorm_(
                &flat,
                max_norm,
                self.config.norm_type,
            )?;
        }
        let (result, _, _, _) = Tensor::f_embedding_bag_padding_idx(
            &self.weight,
            &flat,
            &offsets,
            self.config.scale_grad_by_freq,
            self.config.mode as i64,
            self.config.sparse,
            flat_weights.as_ref(),
            include_last_offset,
            self.config.padding_idx,
        )?;
        Ok(result)
    }
}
