//! Reusable DETR-style matching, detection and mask losses.

use anyhow::{Result, ensure};
use tch::{Device, Kind, Reduction, Tensor, no_grad_guard};

fn normalizer(count: f64) -> Result<()> {
    ensure!(
        count.is_finite() && count > 0.0,
        "loss normalizer must be finite and positive"
    );
    Ok(())
}

/// DETR Dice mask loss. Each first-axis element is one mask.
pub fn dice_loss(logits: &Tensor, targets: &Tensor, num_boxes: f64) -> Result<Tensor> {
    normalizer(num_boxes)?;
    let (input, target) = flattened_masks(logits, targets)?;
    let prob = input.f_sigmoid()?;
    let sum = |x: &Tensor| x.f_sum_dim_intlist(&[1i64][..], false, None);
    let numerator = sum(&prob.f_mul(&target)?)?
        .f_mul_scalar(2.0)?
        .f_add_scalar(1.0)?;
    let denominator = sum(&prob)?.f_add(&sum(&target)?)?.f_add_scalar(1.0)?;
    Ok(numerator
        .f_div(&denominator)?
        .f_rsub_scalar(1.0)?
        .f_sum(None)?
        .f_div_scalar(num_boxes)?)
}

/// DETR sigmoid focal mask loss. A negative alpha disables class reweighting.
pub fn sigmoid_focal_loss(
    logits: &Tensor,
    targets: &Tensor,
    num_boxes: f64,
    alpha: f64,
    gamma: f64,
) -> Result<Tensor> {
    normalizer(num_boxes)?;
    ensure!(
        alpha.is_finite() && alpha <= 1.0 && gamma.is_finite() && gamma >= 0.0,
        "invalid focal alpha or gamma"
    );
    let (input, target) = flattened_masks(logits, targets)?;
    let prob = input.f_sigmoid()?;
    // 1 - p_t, expressed without subtracting near-one probabilities from one.
    let one_minus_pt = prob
        .f_rsub_scalar(1.0)?
        .f_mul(&target)?
        .f_add(&prob.f_mul(&target.f_rsub_scalar(1.0)?)?)?;
    let mut loss = input
        .f_binary_cross_entropy_with_logits(
            &target,
            None::<&Tensor>,
            None::<&Tensor>,
            Reduction::None,
        )?
        .f_mul(&one_minus_pt.f_pow_tensor_scalar(gamma)?)?;
    if alpha >= 0.0 {
        let weight = target
            .f_mul_scalar(alpha)?
            .f_add(&target.f_rsub_scalar(1.0)?.f_mul_scalar(1.0 - alpha)?)?;
        loss = loss.f_mul(&weight)?;
    }
    Ok(loss
        .f_mean_dim(&[1i64][..], false, None)?
        .f_sum(None)?
        .f_div_scalar(num_boxes)?)
}

fn flattened_masks(logits: &Tensor, targets: &Tensor) -> Result<(Tensor, Tensor)> {
    ensure!(
        logits.dim() >= 2
            && targets.size() == logits.size()
            && logits.size()[1..].iter().all(|&length| length > 0),
        "mask inputs must have matching [num_masks, ...] shapes"
    );
    let logits = geometry_precision(logits)?;
    let targets = targets
        .f_to_device(logits.device())?
        .f_to_kind(logits.f_kind()?)?;
    Ok((logits.f_flatten(1, -1)?, targets.f_flatten(1, -1)?))
}

fn geometry_precision(t: &Tensor) -> Result<Tensor> {
    let kind = match t.f_kind()? {
        Kind::Float | Kind::Double => return Ok(t.shallow_clone()),
        _ => Kind::Float,
    };
    Ok(t.f_to_kind(kind)?)
}

/// Converts boxes from center-x, center-y, width, height to corner coordinates.
pub fn center_to_corners_format(boxes: &Tensor) -> Result<Tensor> {
    ensure!(
        boxes.size().last() == Some(&4),
        "box coordinates must have four values per box"
    );
    let boxes = geometry_precision(boxes)?;
    let center = boxes.f_narrow(-1, 0, 2)?;
    let half = boxes.f_narrow(-1, 2, 2)?.f_mul_scalar(0.5)?;
    Ok(Tensor::f_cat(
        &[center.f_sub(&half)?, center.f_add(&half)?],
        -1,
    )?)
}

/// Pairwise GIoU for two [N,4] and [M,4] tensors of corner-format boxes.
pub fn generalized_box_iou(first: &Tensor, second: &Tensor) -> Result<Tensor> {
    ensure!(
        first.size2()?.1 == 4 && second.size2()?.1 == 4 && first.device() == second.device(),
        "generalized box IoU expects [N,4] boxes on one device"
    );
    giou(
        &geometry_precision(first)?.f_unsqueeze(1)?,
        &geometry_precision(second)?.f_unsqueeze(0)?,
    )
}

fn giou(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (a0, a1) = (a.f_narrow(-1, 0, 2)?, a.f_narrow(-1, 2, 2)?);
    let (b0, b1) = (b.f_narrow(-1, 0, 2)?, b.f_narrow(-1, 2, 2)?);
    let area = |lo: &Tensor, hi: &Tensor| {
        hi.f_sub(lo)?
            .f_clamp_min(0.0)?
            .f_prod_dim_int(-1, false, None)
    };
    let intersection = area(&a0.f_maximum(&b0)?, &a1.f_minimum(&b1)?)?;
    let union = area(&a0, &a1)?
        .f_add(&area(&b0, &b1)?)?
        .f_sub(&intersection)?;
    let enclosing = area(&a0.f_minimum(&b0)?, &a1.f_maximum(&b1)?)?;
    let nonzero = |t: &Tensor| t.f_masked_fill(&t.f_eq(0.0)?, 1.0);
    Ok(intersection
        .f_div(&nonzero(&union)?)?
        .f_sub(&enclosing.f_sub(&union)?.f_div(&nonzero(&enclosing)?)?)?)
}

#[derive(Debug, Clone, Copy)]
pub struct DetectionTarget<'a> {
    pub class_labels: &'a Tensor,
    /// [target_count, 4] boxes with center-x, center-y, width, height.
    pub boxes: &'a Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct HungarianMatcher {
    pub class_cost: f64,
    pub bbox_cost: f64,
    pub giou_cost: f64,
}

impl Default for HungarianMatcher {
    fn default() -> Self {
        Self {
            class_cost: 1.0,
            bbox_cost: 5.0,
            giou_cost: 2.0,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DetectionMatch {
    pub predictions: Vec<i64>,
    pub targets: Vec<i64>,
}

impl HungarianMatcher {
    pub fn match_image(
        &self,
        logits: &Tensor,
        boxes: &Tensor,
        target: DetectionTarget<'_>,
    ) -> Result<DetectionMatch> {
        let _guard = no_grad_guard();
        let weights = [self.class_cost, self.bbox_cost, self.giou_cost];
        ensure!(
            weights.iter().all(|&x| x.is_finite() && x >= 0.0) && weights.iter().any(|&x| x > 0.0),
            "invalid matching cost weights"
        );
        let (queries, classes) = logits.size2()?;
        let labels = target_labels(target, classes, logits.device())?;
        ensure!(
            boxes.size() == [queries, 4] && boxes.device() == logits.device(),
            "invalid predicted box shape or device"
        );
        let count = labels.size()[0];
        if queries == 0 || count == 0 {
            return Ok(DetectionMatch::default());
        }

        let boxes = geometry_precision(boxes)?;
        let actual = target
            .boxes
            .f_to_device(boxes.device())?
            .f_to_kind(boxes.f_kind()?)?;
        let class = geometry_precision(logits)?
            .f_softmax(-1, None)?
            .f_index_select(1, &labels)?;
        let bbox = Tensor::f_cdist(&boxes, &actual, 1.0, None)?;
        let giou = generalized_box_iou(
            &center_to_corners_format(&boxes)?,
            &center_to_corners_format(&actual)?,
        )?;
        let cost = bbox
            .f_mul_scalar(self.bbox_cost)?
            .f_sub(&class.f_mul_scalar(self.class_cost)?)?
            .f_sub(&giou.f_mul_scalar(self.giou_cost)?)?;
        let flat = cost
            .f_to_device(Device::Cpu)?
            .f_to_kind(Kind::Double)?
            .f_reshape([-1])?;
        assignment(
            Vec::<f64>::try_from(flat)?,
            usize::try_from(queries)?,
            usize::try_from(count)?,
        )
    }
}

fn target_labels(target: DetectionTarget<'_>, classes: i64, device: Device) -> Result<Tensor> {
    let (count, width) = target.boxes.size2()?;
    ensure!(
        classes > 1
            && width == 4
            && target.class_labels.size() == [count]
            && matches!(target.class_labels.f_kind()?, Kind::Int | Kind::Int64),
        "invalid object detection target"
    );
    let labels = target
        .class_labels
        .f_to_device(device)?
        .f_to_kind(Kind::Int64)?;
    ensure!(
        labels
            .f_ge(0)?
            .f_logical_and(&labels.f_lt(classes - 1)?)?
            .f_all()?
            .f_int64_value(&[])?
            != 0,
        "object class label must exclude the final no-object class"
    );
    Ok(labels)
}

// Shortest augmenting path Hungarian solver for a rectangular cost matrix.
// Internally assign the smaller dimension to the larger one.
fn assignment(mut costs: Vec<f64>, queries: usize, targets: usize) -> Result<DetectionMatch> {
    let transposed = queries > targets;
    let (rows, cols) = if transposed {
        (targets, queries)
    } else {
        (queries, targets)
    };
    let scale = costs
        .iter()
        .filter(|x| x.is_finite())
        .map(|x| x.abs())
        .fold(1.0, f64::max);
    let invalid = 2.0 * rows as f64 + 1.0;
    for cost in &mut costs {
        *cost = if cost.is_finite() {
            *cost / scale
        } else {
            invalid
        };
    }
    let cost = |i: usize, j: usize| {
        if transposed {
            costs[j * targets + i]
        } else {
            costs[i * targets + j]
        }
    };
    let mut u = vec![0.0; rows + 1];
    let mut v = vec![0.0; cols + 1];
    let mut assigned = vec![0usize; cols + 1];
    let mut previous = vec![0; cols + 1];

    for row in 1..=rows {
        assigned[0] = row;
        let mut col = 0;
        let mut used = vec![false; cols + 1];
        let mut minimum = vec![f64::INFINITY; cols + 1];
        loop {
            used[col] = true;
            let row = assigned[col];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for j in 1..=cols {
                if !used[j] {
                    let reduced = cost(row - 1, j - 1) - u[row] - v[j];
                    if reduced < minimum[j] {
                        minimum[j] = reduced;
                        previous[j] = col;
                    }
                    if minimum[j] < delta {
                        delta = minimum[j];
                        next = j;
                    }
                }
            }
            ensure!(
                next != 0 && delta.is_finite(),
                "cannot find detection assignment"
            );
            for j in 0..=cols {
                if used[j] {
                    u[assigned[j]] += delta;
                    v[j] -= delta;
                } else {
                    minimum[j] -= delta;
                }
            }
            col = next;
            if assigned[col] == 0 {
                break;
            }
        }
        while col != 0 {
            let prev = previous[col];
            assigned[col] = assigned[prev];
            col = prev;
        }
    }
    let mut pairs: Vec<_> = assigned
        .into_iter()
        .enumerate()
        .skip(1)
        .filter_map(|(col, row)| {
            if row == 0 {
                None
            } else if transposed {
                Some((col - 1, row - 1))
            } else {
                Some((row - 1, col - 1))
            }
        })
        .collect();
    pairs.sort_unstable();
    Ok(DetectionMatch {
        predictions: pairs
            .iter()
            .map(|p| i64::try_from(p.0))
            .collect::<std::result::Result<_, _>>()?,
        targets: pairs
            .iter()
            .map(|p| i64::try_from(p.1))
            .collect::<std::result::Result<_, _>>()?,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct DetrLossOptions {
    pub matcher: HungarianMatcher,
    pub no_object_weight: f64,
    pub bbox_loss_weight: f64,
    pub giou_loss_weight: f64,
    /// Optional distributed average target count. Clamped to at least one.
    pub num_boxes: Option<f64>,
}

impl Default for DetrLossOptions {
    fn default() -> Self {
        Self {
            matcher: HungarianMatcher::default(),
            no_object_weight: 0.1,
            bbox_loss_weight: 5.0,
            giou_loss_weight: 2.0,
            num_boxes: None,
        }
    }
}

#[derive(Debug)]
pub struct DetrLossOutput {
    pub loss: Tensor,
    pub loss_ce: Tensor,
    pub loss_bbox: Tensor,
    pub loss_giou: Tensor,
    pub cardinality_error: Tensor,
    pub matches: Vec<DetectionMatch>,
}

/// Computes DETR detection losses for one set of decoder queries.
pub fn detr_detection_loss(
    logits: &Tensor,
    boxes: &Tensor,
    targets: &[DetectionTarget<'_>],
    options: DetrLossOptions,
) -> Result<DetrLossOutput> {
    let (batch, queries, classes) = logits.size3()?;
    ensure!(
        batch > 0
            && queries > 0
            && targets.len() == usize::try_from(batch)?
            && boxes.size() == [batch, queries, 4]
            && boxes.device() == logits.device(),
        "invalid DETR batch or box shape"
    );
    ensure!(
        [
            options.no_object_weight,
            options.bbox_loss_weight,
            options.giou_loss_weight
        ]
        .into_iter()
        .all(|w| w.is_finite() && w >= 0.0),
        "invalid DETR loss weights"
    );
    let device = logits.device();
    let mut matches = Vec::new();
    let mut classes_for_query = Vec::new();
    let mut predicted = Vec::new();
    let mut actual = Vec::new();
    let mut counts = Vec::new();
    for (batch_index, &target) in targets.iter().enumerate() {
        let index = i64::try_from(batch_index)?;
        let logits = logits.f_get(index)?;
        let boxes = boxes.f_get(index)?;
        let matched = options.matcher.match_image(&logits, &boxes, target)?;
        let labels = target_labels(target, classes, device)?;
        counts.push(labels.size()[0]);
        let from = Tensor::f_from_slice(&matched.predictions)?.f_to_device(device)?;
        let to = Tensor::f_from_slice(&matched.targets)?.f_to_device(device)?;
        let mut classes = Tensor::f_full([queries], classes - 1, (Kind::Int64, device))?;
        let _ = classes.f_index_copy_(0, &from, &labels.f_index_select(0, &to)?)?;
        classes_for_query.push(classes);
        predicted.push(geometry_precision(&boxes.f_index_select(0, &from)?)?);
        let target_boxes = target.boxes.f_to_device(device)?.f_index_select(0, &to)?;
        actual.push(
            geometry_precision(&target_boxes)?.f_to_kind(predicted.last().unwrap().f_kind()?)?,
        );
        matches.push(matched);
    }
    let logits = geometry_precision(logits)?;
    let weight = Tensor::f_cat(
        &[
            Tensor::f_ones([classes - 1], (logits.f_kind()?, device))?,
            Tensor::f_full([1], options.no_object_weight, (logits.f_kind()?, device))?,
        ],
        0,
    )?;
    let labels = Tensor::f_stack(&classes_for_query, 0)?;
    let loss_ce = logits.f_transpose(1, 2)?.f_cross_entropy_loss(
        &labels,
        Some(&weight),
        Reduction::Mean,
        -100,
        0.0,
    )?;
    let predicted = Tensor::f_cat(&predicted, 0)?;
    let actual = Tensor::f_cat(&actual, 0)?;
    let count = options
        .num_boxes
        .unwrap_or_else(|| counts.iter().map(|&n| n as f64).sum());
    ensure!(count.is_finite() && count >= 0.0, "invalid DETR normalizer");
    let count = count.max(1.0);
    let loss_bbox = predicted
        .f_sub(&actual)?
        .f_abs()?
        .f_sum(None)?
        .f_div_scalar(count)?;
    let loss_giou = giou(
        &center_to_corners_format(&predicted)?,
        &center_to_corners_format(&actual)?,
    )?
    .f_rsub_scalar(1.0)?
    .f_sum(None)?
    .f_div_scalar(count)?;
    let loss = loss_ce
        .f_add(&loss_bbox.f_mul_scalar(options.bbox_loss_weight)?)?
        .f_add(&loss_giou.f_mul_scalar(options.giou_loss_weight)?)?;
    let _guard = no_grad_guard();
    let predicted_counts = logits
        .f_argmax(-1, false)?
        .f_ne(classes - 1)?
        .f_sum_dim_intlist(&[1i64][..], false, Kind::Float)?;
    let counts = Tensor::f_from_slice(&counts)?
        .f_to_device(device)?
        .f_to_kind(Kind::Float)?;
    let cardinality_error = predicted_counts.f_l1_loss(&counts, Reduction::Mean)?;
    Ok(DetrLossOutput {
        loss,
        loss_ce,
        loss_bbox,
        loss_giou,
        cardinality_error,
        matches,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct DetrSegmentationOptions {
    pub detection: DetrLossOptions,
    pub mask_loss_weight: f64,
    pub dice_loss_weight: f64,
}

impl Default for DetrSegmentationOptions {
    fn default() -> Self {
        Self {
            detection: Default::default(),
            mask_loss_weight: 1.0,
            dice_loss_weight: 1.0,
        }
    }
}

#[derive(Debug)]
pub struct DetrSegmentationLossOutput {
    pub loss: Tensor,
    pub detection: DetrLossOutput,
    pub loss_mask: Tensor,
    pub loss_dice: Tensor,
}

/// Adds matched mask supervision to the DETR detection loss. Target masks
/// are padded on the bottom/right to the largest target resolution.
pub fn detr_segmentation_loss(
    logits: &Tensor,
    boxes: &Tensor,
    pred_masks: &Tensor,
    targets: &[DetectionTarget<'_>],
    target_masks: &[Tensor],
    options: DetrSegmentationOptions,
) -> Result<DetrSegmentationLossOutput> {
    let (batch, queries, _) = logits.size3()?;
    let (mask_batch, mask_queries, pred_h, pred_w) = pred_masks.size4()?;
    ensure!(
        mask_batch == batch
            && mask_queries == queries
            && pred_h > 0
            && pred_w > 0
            && pred_masks.device() == logits.device()
            && target_masks.len() == targets.len(),
        "incompatible DETR mask shapes or device"
    );
    ensure!(
        [options.mask_loss_weight, options.dice_loss_weight]
            .into_iter()
            .all(|w| w.is_finite() && w >= 0.0),
        "invalid DETR mask loss weights"
    );

    let mut height = 0;
    let mut width = 0;
    let mut count = 0.0;
    for (masks, target) in target_masks.iter().zip(targets) {
        let (m, h, w) = masks.size3()?;
        ensure!(
            m == target.boxes.size2()?.0 && h > 0 && w > 0,
            "target masks must match target boxes"
        );
        height = height.max(h);
        width = width.max(w);
        count += m as f64;
    }

    let detection = detr_detection_loss(logits, boxes, targets, options.detection)?;
    let (loss_mask, loss_dice) = if detection.matches.iter().all(|m| m.predictions.is_empty()) {
        let zero = pred_masks.f_sum(None)?.f_mul_scalar(0.0)?;
        (zero.shallow_clone(), zero)
    } else {
        let device = pred_masks.device();
        let mut predicted = Vec::new();
        let mut actual = Vec::new();
        for (index, (matched, target)) in detection.matches.iter().zip(target_masks).enumerate() {
            if matched.predictions.is_empty() {
                continue;
            }
            let from = Tensor::f_from_slice(&matched.predictions)?.f_to_device(device)?;
            let to = Tensor::f_from_slice(&matched.targets)?.f_to_device(target.device())?;
            predicted.push(
                pred_masks
                    .f_get(i64::try_from(index)?)?
                    .f_index_select(0, &from)?,
            );
            let (_, h, w) = target.size3()?;
            actual.push(
                target
                    .f_index_select(0, &to)?
                    .f_to_device(device)?
                    .f_constant_pad_nd([0, width - w, 0, height - h])?,
            );
        }
        let predicted = Tensor::f_cat(&predicted, 0)?
            .f_unsqueeze(1)?
            .f_upsample_bilinear2d([height, width], false, None, None)?
            .f_squeeze_dim(1)?;
        let actual = Tensor::f_cat(&actual, 0)?;
        let count = options.detection.num_boxes.unwrap_or(count).max(1.0);
        (
            sigmoid_focal_loss(&predicted, &actual, count, 0.25, 2.0)?,
            dice_loss(&predicted, &actual, count)?,
        )
    };
    let loss = detection
        .loss
        .f_add(&loss_mask.f_mul_scalar(options.mask_loss_weight)?)?
        .f_add(&loss_dice.f_mul_scalar(options.dice_loss_weight)?)?;
    Ok(DetrSegmentationLossOutput {
        loss,
        detection,
        loss_mask,
        loss_dice,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_assignment_optimizes_over_all_pairs() -> Result<()> {
        // Greedily choosing the first zero gives 10. The optimum costs 4.
        let optimal = assignment(vec![0., 2., 3., 2., 10., 10.], 2, 3)?;
        assert_eq!(
            optimal,
            DetectionMatch {
                predictions: vec![0, 1],
                targets: vec![1, 0]
            }
        );
        let transpose = assignment(vec![0., 2., 2., 10., 3., 10.], 3, 2)?;
        assert_eq!(transpose, optimal);
        let nonfinite = assignment(vec![f64::NAN, 2., 3., f64::INFINITY], 2, 2)?;
        assert_eq!(nonfinite, optimal);
        Ok(())
    }
}
