//! Reference scalars from the installed Python Transformers loss functions.

use tch::{Device, Kind, Reduction, Tensor};

use super::loss_for_object_detection::*;
use super::*;

fn near(actual: &Tensor, expected: f64) -> Result<()> {
    let actual = actual.f_double_value(&[])?;
    assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
    Ok(())
}

fn logits(device: Device) -> Result<Tensor> {
    Ok(Tensor::f_from_slice(&[
        2.0f32, 0., -1., 0., 3., 0., 1., -1., 2., 0., 0., 1., 0., 1., 0., 2., 2., 1.,
    ])?
    .f_reshape([2, 3, 3])?
    .f_to_device(device)?
    .set_requires_grad(true))
}

#[test]
fn language_model_losses_match_python_and_normalize_accumulated_tokens() -> Result<()> {
    check_language_model_losses(Device::Cpu)?;
    if tch::Cuda::is_available() {
        check_language_model_losses(Device::Cuda(0))?;
    }
    Ok(())
}

fn check_language_model_losses(device: Device) -> Result<()> {
    let logits = logits(device)?;
    let labels = Tensor::f_from_slice(&[0i64, 1, -100, 2, 1, 0])?.f_reshape([2, 3])?;
    near(&causal_lm_loss(&logits, &labels)?, 1.7575784921646118)?;
    let global = CrossEntropyOptions {
        reduction: CrossEntropyReduction::BatchItems(BatchItems::Count(7)),
        ..Default::default()
    };
    let full = causal_lm_loss_with_options(&logits, &labels, None, global)?;
    near(&full, 0.7532479166984558)?;
    let part = |i| -> Result<Tensor> {
        causal_lm_loss_with_options(
            &logits.f_narrow(0, i, 1)?,
            &labels.f_narrow(0, i, 1)?,
            None,
            global,
        )
    };
    assert!(
        part(0)?
            .f_add(&part(1)?)?
            .f_allclose(&full, 1e-6, 1e-6, false)?
    );
    let shifted = Tensor::f_from_slice(&[0i64, 0, -1, 2, 2, -1])?.f_reshape([2, 3])?;
    near(
        &causal_lm_loss_with_options(
            &logits,
            &labels,
            Some(&shifted),
            CrossEntropyOptions {
                ignore_index: -1,
                ..Default::default()
            },
        )?,
        1.3419146537780762,
    )?;
    let count = Tensor::f_from_slice(&[7i64])?.f_squeeze_dim(0)?;
    let masked = masked_lm_loss(
        &logits.f_to_kind(Kind::Double)?,
        &labels,
        CrossEntropyOptions {
            reduction: CrossEntropyReduction::BatchItems(BatchItems::Tensor(&count)),
            ..Default::default()
        },
    )?;
    assert_eq!(masked.kind(), Kind::Float);
    near(&masked, 0.3185218870639801)?;
    let ignored = labels.f_full_like(-100)?;
    near(&causal_lm_loss(&logits, &ignored)?, 0.0)?;
    assert!(
        causal_lm_loss_with_options(&logits, &ignored, None, Default::default())?
            .f_double_value(&[])?
            .is_nan()
    );
    near(
        &causal_lm_loss(&logits.f_narrow(1, 0, 1)?, &labels.f_narrow(1, 0, 1)?)?,
        0.0,
    )?;
    full.f_add(&masked)?.f_backward()?;
    assert!(logits.f_grad()?.f_abs()?.f_sum(None)?.f_double_value(&[])? > 0.0);
    Ok(())
}

#[test]
fn qa_segmentation_and_ctc_match_transformers_reference() -> Result<()> {
    let start = Tensor::f_from_slice(&[0.0f32, 1., 3., 4., 2., 1.])?.f_reshape([2, 3])?;
    let end = Tensor::f_from_slice(&[1.0f32, 1., 1., 0., 2., 1.])?.f_reshape([2, 3])?;
    let start_pos = Tensor::f_from_slice(&[2i64, 9])?.f_reshape([2, 1])?;
    let end_pos = Tensor::f_from_slice(&[1i64, 1])?;
    near(
        &question_answering_loss(&start, &end, Some(&start_pos), Some(&end_pos))?.unwrap(),
        0.4614776074886322,
    )?;

    let scores = Tensor::f_from_slice(&[1.0f32, 0., 0., 2.])?
        .f_reshape([1, 2, 1, 2])?
        .set_requires_grad(true);
    let aux = scores.f_mul_scalar(0.2)?;
    let labels = Tensor::f_from_slice(&[0i64, 255, 1, 0, 1, 1])?.f_reshape([1, 2, 3])?;
    let loss = semantic_segmentation_loss(
        &scores,
        &labels,
        Some(&aux),
        SemanticSegmentationOptions {
            cross_entropy: CrossEntropyOptions {
                ignore_index: 255,
                reduction: CrossEntropyReduction::BatchItems(BatchItems::Count(5)),
            },
            ..Default::default()
        },
    )?;
    near(&loss, 0.500227689743042)?;
    loss.f_backward()?;
    assert!(scores.f_grad()?.defined());

    let ctc_labels = Tensor::f_from_slice(&[1i64, -100, 0, 2, 1, 0])?.f_reshape([2, 3])?;
    let lengths = Tensor::f_from_slice(&[3i64, 2])?;
    let options = CtcLossOptions {
        reduction: Reduction::None,
        ..Default::default()
    };
    let device = Device::Cpu;
    let probs = logits(device)?;
    let output = ctc_loss(&probs, &ctc_labels, &lengths, options)?;
    near(&output.f_get(0)?, 1.3495248556137085)?;
    near(&output.f_get(1)?, 1.1028892993927002)?;
    output.f_sum(None)?.f_backward()?;
    assert!(probs.f_grad()?.defined());
    assert!(ctc_loss(&probs, &ctc_labels.f_full_like(4)?, &lengths, options).is_err());
    Ok(())
}

#[test]
fn detr_matching_and_mask_losses_match_python_reference() -> Result<()> {
    let logits = Tensor::f_from_slice(&[0.0f32, 4., -2., 4., 0., -2., 0., 0., 4.])?
        .f_reshape([1, 3, 3])?
        .set_requires_grad(true);
    let boxes = Tensor::f_from_slice(&[
        0.7f32, 0.7, 0.2, 0.2, 0.2, 0.2, 0.3, 0.2, 0.2, 0.8, 0.1, 0.1,
    ])?
    .f_reshape([1, 3, 4])?
    .set_requires_grad(true);
    let masks = Tensor::f_from_slice(&[0.0f32, 1., 0., 1., 2., 3., 0., 1., 0., -1., 0., -1.])?
        .f_reshape([1, 3, 2, 2])?
        .set_requires_grad(true);
    let classes = Tensor::f_from_slice(&[0i64, 1])?;
    let expected_boxes =
        Tensor::f_from_slice(&[0.2f32, 0.2, 0.2, 0.2, 0.7, 0.7, 0.2, 0.2])?.f_reshape([2, 4])?;
    let expected_masks =
        Tensor::f_from_slice(&[1.0f32, 1., 0., 0., 0., 1., 0., 1.])?.f_reshape([2, 2, 2])?;
    let target = DetectionTarget {
        class_labels: &classes,
        boxes: &expected_boxes,
    };
    let output = detr_segmentation_loss(
        &logits,
        &boxes,
        &masks,
        &[target],
        &[expected_masks],
        Default::default(),
    )?;
    assert_eq!(
        output.detection.matches,
        [DetectionMatch {
            predictions: vec![0, 1],
            targets: vec![1, 0]
        }]
    );
    near(&output.detection.loss_ce, 0.021314240992069244)?;
    near(&output.detection.loss_bbox, 0.05000000447034836)?;
    near(&output.detection.loss_giou, 0.1666666567325592)?;
    near(&output.detection.cardinality_error, 0.0)?;
    near(&output.loss_mask, 0.11601298302412033)?;
    near(&output.loss_dice, 0.2560136914253235)?;
    output.loss.f_backward()?;
    for param in [&logits, &boxes, &masks] {
        assert!(param.f_grad()?.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    }

    let classes = classes.f_narrow(0, 0, 0)?;
    let boxes_empty = expected_boxes.f_narrow(0, 0, 0)?;
    let empty = DetectionTarget {
        class_labels: &classes,
        boxes: &boxes_empty,
    };
    let output = detr_detection_loss(&logits, &boxes, &[empty], Default::default())?;
    near(&output.loss_bbox, 0.0)?;
    near(&output.loss_giou, 0.0)?;
    assert!(output.matches[0].predictions.is_empty());
    Ok(())
}
