//! Pixelwise semantic segmentation with an optional auxiliary head.

use anyhow::{Result, ensure};
use tch::Tensor;

use super::{CrossEntropyOptions, fixed_cross_entropy};

#[derive(Debug, Clone, Copy)]
pub struct SemanticSegmentationOptions<'a> {
    pub cross_entropy: CrossEntropyOptions<'a>,
    pub auxiliary_loss_weight: f64,
}

impl Default for SemanticSegmentationOptions<'_> {
    fn default() -> Self {
        Self {
            cross_entropy: CrossEntropyOptions {
                ignore_index: 255,
                ..Default::default()
            },
            auxiliary_loss_weight: 0.4,
        }
    }
}

/// Resizes logits to label resolution with bilinear interpolation before
/// applying cross-entropy. Logits are NCHW and integer labels are NHW.
pub fn semantic_segmentation_loss(
    logits: &Tensor,
    labels: &Tensor,
    auxiliary_logits: Option<&Tensor>,
    options: SemanticSegmentationOptions<'_>,
) -> Result<Tensor> {
    let (batch, height, width) = labels.size3()?;
    let (b, classes, _, _) = logits.size4()?;
    ensure!(
        b == batch && classes > 0 && height > 0 && width > 0,
        "incompatible segmentation shapes"
    );
    let loss = |scores: &Tensor| -> Result<Tensor> {
        fixed_cross_entropy(
            &scores.f_upsample_bilinear2d([height, width], false, None, None)?,
            labels,
            options.cross_entropy,
        )
    };
    let main = loss(logits)?;
    if let Some(aux) = auxiliary_logits {
        let (aux_batch, aux_classes, _, _) = aux.size4()?;
        ensure!(
            aux_batch == batch && aux_classes == classes && aux.device() == logits.device(),
            "auxiliary logits must match the main batch, class count and device"
        );
        ensure!(
            options.auxiliary_loss_weight.is_finite() && options.auxiliary_loss_weight >= 0.0,
            "invalid auxiliary segmentation weight"
        );
        Ok(main.f_add(&loss(aux)?.f_mul_scalar(options.auxiliary_loss_weight)?)?)
    } else {
        Ok(main)
    }
}
