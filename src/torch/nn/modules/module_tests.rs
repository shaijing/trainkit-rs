//! Forward fixtures generated with the installed PyTorch 2.13 torch.nn modules.

use tch::{
    Device, Kind, Tensor,
    nn::{Module, ModuleT, VarStore},
    no_grad_guard,
};

use super::*;

fn init_reference(vars: &VarStore) -> Result<()> {
    let _guard = no_grad_guard();
    for mut parameter in vars.trainable_variables() {
        let count = i64::try_from(parameter.numel())?;
        let values = Tensor::f_arange(count, (parameter.f_kind()?, parameter.device()))?
            .f_div_scalar(count + 1)?
            .f_sub_scalar(0.2)?
            .f_reshape(parameter.size())?;
        parameter.f_copy_(&values)?;
    }
    Ok(())
}

fn seq(shape: &[i64], device: Device) -> Result<Tensor> {
    Ok(
        Tensor::f_arange(shape.iter().product::<i64>(), (Kind::Double, device))?
            .f_reshape(shape)?
            .f_mul_scalar(0.13)?
            .f_sub_scalar(0.4)?,
    )
}

fn compare(actual: &Tensor, flat: &[f64]) -> Result<()> {
    let expected = Tensor::f_from_slice(flat)?
        .f_to_device(actual.device())?
        .f_reshape(actual.size())?;
    assert!(
        actual.f_allclose(&expected, 1e-9, 1e-9, false)?,
        "actual: {:?}",
        Vec::<f64>::try_from(actual.f_reshape([-1])?.f_to_device(Device::Cpu)?)?
    );
    Ok(())
}

#[test]
fn multihead_attention_matches_pytorch_with_cross_attention_and_masks() -> Result<()> {
    let device = Device::Cpu;
    let mut vars = VarStore::new(device);
    vars.set_kind(Kind::Double);
    let attn = MultiheadAttention::new(
        &vars.root(),
        MultiheadAttentionConfig {
            embed_dim: 4,
            num_heads: 2,
            batch_first: true,
            kdim: Some(3),
            vdim: Some(2),
            add_bias_kv: true,
            add_zero_attn: true,
            ..Default::default()
        },
    )?;
    init_reference(&vars)?;
    let query = seq(&[1, 2, 4], device)?;
    let key = seq(&[1, 3, 3], device)?;
    let value = seq(&[1, 3, 2], device)?;
    let padding = Tensor::f_from_slice(&[false, true, false])?.f_reshape([1, 3])?;
    let mask =
        Tensor::f_from_slice(&[false, false, true, false, false, false])?.f_reshape([2, 3])?;
    let options = MultiheadAttentionOptions {
        attn_mask: Some(&mask),
        key_padding_mask: Some(&padding),
        average_attn_weights: false,
        ..Default::default()
    };
    let result = attn.f_forward_t(&query, &key, &value, options, false)?;
    compare(
        &result.output,
        &[
            -0.26221828826017973,
            0.0948874002027498,
            0.4519930886656794,
            0.8090987771286089,
            -0.3131936165201188,
            0.20033404250923353,
            0.713861701538586,
            1.2273893605679382,
        ],
    )?;
    compare(
        &result.weights.unwrap(),
        &[
            0.32632778154093633,
            0.0,
            0.0,
            0.33850615133091055,
            0.3351660671281532,
            0.23752402965617198,
            0.0,
            0.2558283703608381,
            0.2587431446086439,
            0.24790445537434588,
            0.35729699537050896,
            0.0,
            0.0,
            0.2955371804600956,
            0.3471658241693954,
            0.16002051942282078,
            0.0,
            0.4432479191788238,
            0.2273240482830134,
            0.16940751311534202,
        ],
    )?;
    let no_weights = attn.f_forward_t(
        &query,
        &key,
        &value,
        MultiheadAttentionOptions {
            need_weights: false,
            ..options
        },
        true,
    )?;
    assert!(no_weights.weights.is_none());
    assert!(
        result
            .output
            .f_allclose(&no_weights.output, 1e-9, 1e-9, false)?
    );
    no_weights.output.f_sum(Kind::Double)?.f_backward()?;
    assert!(
        vars.trainable_variables()
            .iter()
            .all(|p| p.grad().defined())
    );
    Ok(())
}

#[test]
fn transformer_matches_pytorch_pre_and_post_norm() -> Result<()> {
    check_transformer(Device::Cpu)?;
    if tch::Cuda::is_available() {
        check_transformer(Device::Cuda(0))?;
    }
    Ok(())
}

fn check_transformer(device: Device) -> Result<()> {
    let src = seq(&[1, 3, 4], device)?;
    let tgt = seq(&[1, 2, 4], device)?;
    let tgt_mask = Tensor::f_from_slice(&[false, true, false, false])?
        .f_reshape([2, 2])?
        .f_to_device(device)?;
    let padding = Tensor::f_from_slice(&[false, false, true])?
        .f_reshape([1, 3])?
        .f_to_device(device)?;
    for (norm_first, expected) in [
        (
            false,
            [
                0.022144823487446313,
                0.0,
                -0.16591551731422458,
                0.6661353652409863,
                0.02252856411700848,
                0.0,
                -0.16699164226018046,
                0.6662320515022551,
            ],
        ),
        (
            true,
            [
                0.2683280197663949,
                0.0,
                0.089442673255465,
                0.5366560395327897,
                0.2683280197663949,
                0.0,
                0.089442673255465,
                0.5366560395327897,
            ],
        ),
    ] {
        let mut vars = VarStore::new(device);
        vars.set_kind(Kind::Double);
        let model = Transformer::new(
            &vars.root(),
            TransformerConfig {
                layer: TransformerLayerConfig {
                    d_model: 4,
                    nhead: 2,
                    dim_feedforward: 7,
                    batch_first: true,
                    bias: false,
                    activation: TransformerActivation::Gelu,
                    norm_first,
                    dropout: 0.0,
                    ..Default::default()
                },
                num_encoder_layers: 2,
                num_decoder_layers: 2,
            },
        )?;
        init_reference(&vars)?;
        let out = model.f_forward_t(
            &src,
            &tgt,
            TransformerMasks {
                src: TransformerMask {
                    key_padding_mask: Some(&padding),
                    ..Default::default()
                },
                decoder: TransformerDecoderMasks {
                    tgt: TransformerMask {
                        attn_mask: Some(&tgt_mask),
                        ..Default::default()
                    },
                    memory: TransformerMask {
                        key_padding_mask: Some(&padding),
                        ..Default::default()
                    },
                },
            },
            false,
        )?;
        compare(&out, &expected)?;
    }
    Ok(())
}

#[test]
fn recurrent_modules_and_embedding_bag_use_var_store_parameters() -> Result<()> {
    let vars = VarStore::new(Device::Cpu);
    let root = vars.root();
    let cell = RnnCell::new(&(&root / "cell"), 3, 2, true, RnnNonlinearity::Tanh)?;
    let rnn = Rnn::new(&(&root / "rnn"), 3, 2, RnnConfig::default())?;
    let lstm = LstmCell::new(&(&root / "lstm"), 3, 2, true)?;
    let gru = GruCell::new(&(&root / "gru"), 3, 2, true)?;
    let bag = EmbeddingBag::new(
        &(&root / "bag"),
        5,
        3,
        EmbeddingBagConfig {
            padding_idx: Some(0),
            ..Default::default()
        },
    )?;
    init_reference(&vars)?;
    let inputs = seq(&[4, 3], Device::Cpu)?.f_to_kind(Kind::Float)?;
    let (seq, final_hidden) = rnn.f_forward_t(&inputs, None, false)?;
    let mut hidden = None;
    for i in 0..4 {
        let step = cell.f_forward(&inputs.f_get(i)?, hidden.as_ref())?;
        assert!(step.f_allclose(&seq.f_get(i)?, 1e-6, 1e-6, false)?);
        hidden = Some(step);
    }
    assert!(
        hidden
            .unwrap()
            .f_allclose(&final_hidden.f_squeeze_dim(0)?, 1e-6, 1e-6, false)?
    );
    let (h, c) = lstm.f_forward(&inputs, None)?;
    assert_eq!(h.size(), [4, 2]);
    assert_eq!(c.size(), [4, 2]);
    assert_eq!(gru.f_forward(&inputs.f_get(0)?, None)?.size(), [2]);

    let indices = Tensor::f_from_slice(&[0i64, 1, 2, 3])?.f_reshape([2, 2])?;
    let output = bag.f_forward(&indices, None, None)?;
    let expected = Tensor::f_stack(
        &[
            bag.weight.f_get(1)?,
            bag.weight
                .f_get(2)?
                .f_add(&bag.weight.f_get(3)?)?
                .f_div_scalar(2.0)?,
        ],
        0,
    )?;
    assert!(output.f_allclose(&expected, 1e-6, 1e-6, false)?);
    Ok(())
}

#[test]
fn reusable_single_input_modules_compose_and_track_instance_stats() -> Result<()> {
    let vars = VarStore::new(Device::Cpu);
    let norm = InstanceNorm2d::new(
        &vars.root(),
        1,
        InstanceNormConfig {
            affine: true,
            track_running_stats: true,
            ..Default::default()
        },
    )?;
    let input = Tensor::f_from_slice(&[1.0f32, 3.0, 5.0, 7.0])?.f_reshape([1, 2, 2])?;
    let mean = norm.running_mean.as_ref().unwrap();
    assert_eq!(mean.f_double_value(&[0])?, 0.0);
    let result = norm.f_forward_t(&input, true)?;
    assert!((mean.f_double_value(&[0])? - 0.4).abs() < 1e-6);
    assert!(result.f_mean(None)?.f_double_value(&[])?.abs() < 1e-6);
    let _ = norm.f_forward_t(&input, false)?;
    assert!((mean.f_double_value(&[0])? - 0.4).abs() < 1e-6);

    let rms = RmsNorm::new(&(&vars.root() / "rms"), vec![4], RmsNormConfig::default())?;
    assert_eq!(rms.f_forward(&input.f_flatten(0, -1)?)?.size(), [4]);
    let pipeline = nn::seq_t()
        .add(Relu)
        .add(AdaptiveAvgPool2d::new([1, 1]))
        .add(Flatten::default())
        .add(Dropout { p: 1.0 });
    let input = input.f_unsqueeze(0)?;
    assert_eq!(
        pipeline.forward_t(&input, false).f_double_value(&[0, 0])?,
        4.0
    );
    assert_eq!(
        pipeline.forward_t(&input, true).f_double_value(&[0, 0])?,
        0.0
    );
    let (_, indices) = MaxPool2d::new([2, 2]).f_forward_with_indices(&input)?;
    assert_eq!(indices.f_int64_value(&[0, 0, 0, 0])?, 3);
    assert_eq!(
        Pad::new([1, 2], PaddingMode::Constant(0.0))
            .forward(&input)
            .size(),
        [1, 1, 2, 5]
    );
    Ok(())
}

#[test]
fn upsampling_unpooling_and_containers_match_pytorch_examples() -> Result<()> {
    let x = Tensor::f_from_slice(&[1.0f64, 2.0, 3.0, 4.0])?.f_reshape([1, 1, 2, 2])?;
    let bilinear = UpsamplingBilinear2d(UpsampleSize::Size(vec![3, 3]));
    compare(
        &bilinear.forward(&x),
        &[1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0],
    )?;
    let line = x.f_reshape([1, 1, 4])?;
    let fractional = Upsample::new(UpsampleSize::ScaleFactor(vec![1.7]), UpsampleMode::Nearest);
    compare(
        &fractional.f_forward(&line)?,
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
    )?;

    let (pooled, indices) = MaxPool1d::new([2]).f_forward_with_indices(&line)?;
    compare(
        &MaxUnpool1d::new([2]).f_forward(&pooled, &indices, None)?,
        &[0.0, 2.0, 0.0, 4.0],
    )?;
    let (pooled, indices) = MaxPool2d::new([2, 2]).f_forward_with_indices(&x)?;
    compare(
        &MaxUnpool2d::new([2, 2]).f_forward(&pooled, &indices, Some(&[1, 1, 2, 2]))?,
        &[0.0, 0.0, 0.0, 4.0],
    )?;
    let cube = x.f_unsqueeze(2)?;
    let (pooled, indices) = MaxPool3d::new([1, 2, 2]).f_forward_with_indices(&cube)?;
    compare(
        &MaxUnpool3d::new([1, 2, 2]).f_forward(&pooled, &indices, None)?,
        &[0.0, 0.0, 0.0, 4.0],
    )?;
    assert!(
        MaxUnpool2d::new([2, 2])
            .f_forward(&x, &indices, None)
            .is_err()
    );

    let mut list = ModuleList::new();
    list.push(Relu);
    list.push(Flatten::default());
    let mut dict = ModuleDict::new();
    dict.insert("dropout", Dropout { p: 1.0 })?;
    dict.insert("scale", UpsamplingNearest2d(UpsampleSize::Size(vec![4, 4])))?;
    let eval = dict["dropout"].forward_t(&x, false);
    assert!(eval.f_equal(&x)?);
    assert_eq!(dict["scale"].forward_t(&x, false).size(), [1, 1, 4, 4]);
    assert_eq!(
        list[1].forward_t(&list[0].forward_t(&x, true), true).size(),
        [1, 4]
    );
    assert_eq!(
        dict.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        ["dropout", "scale"]
    );
    Ok(())
}

#[test]
fn configured_activations_distances_and_losses_use_native_parameters() -> Result<()> {
    let x = Tensor::f_from_slice(&[-2.0f64, 0.0, 2.0])?.set_requires_grad(true);
    let out = LeakyRelu {
        negative_slope: 0.2,
    }
    .f_forward(&x)?;
    compare(&out, &[-0.4, 0.0, 2.0])?;
    compare(
        &Hardtanh {
            min_val: -0.5,
            max_val: 1.0,
        }
        .f_forward(&x)?,
        &[-0.5, 0.0, 1.0],
    )?;
    compare(
        &Elu { alpha: 2.0 }.f_forward(&x)?,
        &[2.0 * (-2.0f64).exp_m1(), 0.0, 2.0],
    )?;
    compare(
        &Celu { alpha: 2.0 }.f_forward(&x)?,
        &[2.0 * (-1.0f64).exp_m1(), 0.0, 2.0],
    )?;
    let soft = Softplus {
        beta: 2.0,
        threshold: 3.0,
    }
    .f_forward(&x)?;
    compare(
        &soft,
        &[(-4.0f64).exp().ln_1p() / 2.0, 2.0f64.ln() / 2.0, 2.0],
    )?;
    out.f_sum(None)?.f_backward()?;
    compare(&x.f_grad()?, &[0.2, 0.2, 1.0])?;

    let a = Tensor::f_from_slice(&[1.0f64, 0.0])?.f_reshape([1, 2])?;
    let b = Tensor::f_from_slice(&[0.0f64, 1.0])?.f_reshape([1, 2])?;
    compare(&CosineSimilarity::default().f_forward(&a, &b)?, &[0.0])?;
    compare(
        &PairwiseDistance {
            eps: 0.0,
            ..Default::default()
        }
        .f_forward(&a, &b)?,
        &[2.0f64.sqrt()],
    )?;
    compare(
        &TripletMarginLoss {
            eps: 0.0,
            ..Default::default()
        }
        .f_forward(&a, &b, &a)?,
        &[1.0 + 2.0f64.sqrt()],
    )?;
    let label = Tensor::f_ones([1], (Kind::Double, Device::Cpu))?;
    compare(
        &CosineEmbeddingLoss::default().f_forward(&a, &b, &label)?,
        &[1.0],
    )?;

    let probs = Tensor::f_full([2, 2], 0.5, (Kind::Double, Device::Cpu))?;
    let target = Tensor::f_from_slice(&[1.0f64, 0.0, 0.0, 1.0])?.f_reshape([2, 2])?;
    let kl = KlDivLoss {
        reduction: KlDivReduction::BatchMean,
        log_target: false,
    };
    compare(&kl.f_forward(&probs.f_log()?, &target)?, &[2.0f64.ln()])?;
    let log_probs = Tensor::f_full([1, 1, 2], 0.5, (Kind::Double, Device::Cpu))?.f_log()?;
    let length = Tensor::f_from_slice(&[1i64])?;
    compare(
        &CtcLoss::default().f_forward(&log_probs, &length, &length, &length)?,
        &[2.0f64.ln()],
    )?;
    Ok(())
}

#[test]
fn lazy_parameters_materialize_in_the_var_store() -> Result<()> {
    let vars = VarStore::new(Device::Cpu);
    let root = vars.root();
    let linear = LazyLinear::new(&(&root / "linear"), 3, true)?;
    let conv = LazyConv2d::new(&(&root / "conv"), 4, LazyConvConfig::new([3, 3]))?;
    let transposed =
        LazyConvTranspose1d::new(&(&root / "transposed"), 3, LazyConvConfig::new([3]))?;
    assert!(!linear.is_initialized()?);
    let input = Tensor::f_ones([2, 5], (Kind::Float, Device::Cpu))?;
    let out = linear.f_forward(&input)?;
    assert!(linear.is_initialized()?);
    assert_eq!(out.size(), [2, 3]);
    assert_eq!(vars.variables()["linear.weight"].size(), [3, 5]);
    assert!(
        linear
            .f_forward(&Tensor::f_ones([2, 6], (Kind::Float, Device::Cpu))?)
            .is_err()
    );
    out.f_sum(None)?.f_backward()?;
    assert!(vars.variables()["linear.weight"].grad().defined());
    assert_eq!(
        conv.f_forward(&Tensor::f_ones([2, 6, 6], (Kind::Float, Device::Cpu))?)?
            .size(),
        [4, 4, 4]
    );
    assert_eq!(vars.variables()["conv.weight"].size(), [4, 2, 3, 3]);
    assert_eq!(
        transposed
            .f_forward(&Tensor::f_ones([2, 5], (Kind::Float, Device::Cpu))?)?
            .size(),
        [3, 7]
    );
    Ok(())
}

#[test]
fn synchronized_batch_norm_matches_concatenated_batch() -> Result<()> {
    use std::cell::RefCell;
    struct Peer<'a> {
        values: &'a Tensor,
        mean: RefCell<Option<Tensor>>,
    }
    impl SyncBatchNormCollective for Peer<'_> {
        fn all_sum(&self, local: &Tensor) -> Result<Tensor> {
            let mut mean = self.mean.borrow_mut();
            if let Some(mean) = mean.as_ref() {
                let peer = self.values.f_sub(mean)?.f_square()?.f_sum_dim_intlist(
                    &[0i64][..],
                    false,
                    None,
                )?;
                return Ok(local.f_add(&peer)?);
            }
            let total = local.f_add(&Tensor::f_cat(
                &[
                    self.values.f_sum_dim_intlist(&[0i64][..], false, None)?,
                    Tensor::f_full(
                        [1],
                        self.values.size()[0],
                        (local.f_kind()?, local.device()),
                    )?,
                ],
                0,
            )?)?;
            let count = total.f_get(2)?.f_double_value(&[])?;
            *mean = Some(total.f_narrow(0, 0, 2)?.f_div_scalar(count)?);
            Ok(total)
        }
    }

    let mut vars = VarStore::new(Device::Cpu);
    vars.set_kind(Kind::Double);
    let root = vars.root();
    let config = SyncBatchNormConfig::default();
    let synced = SyncBatchNorm::new(&(&root / "synced"), 2, config)?;
    let baseline = SyncBatchNorm::new(&(&root / "baseline"), 2, config)?;
    let local = Tensor::f_from_slice(&[1.0f64, 2.0, 4.0, 6.0])?
        .f_reshape([2, 2])?
        .set_requires_grad(true);
    let remote = Tensor::f_from_slice(&[9.0f64, -1.0])?
        .f_reshape([1, 2])?
        .set_requires_grad(true);
    let collective = Peer {
        values: &remote,
        mean: RefCell::new(None),
    };
    let actual = synced.f_forward_t(&local, true, Some(&collective))?;
    let combined = Tensor::f_cat(&[&local, &remote], 0)?;
    let expected = baseline
        .f_forward_t(&combined, true, None)?
        .f_narrow(0, 0, 2)?;
    assert!(actual.f_allclose(&expected, 1e-9, 1e-9, false)?);
    for (actual, expected) in [
        (&synced.running_mean, &baseline.running_mean),
        (&synced.running_var, &baseline.running_var),
    ] {
        assert!(actual.as_ref().unwrap().f_allclose(
            expected.as_ref().unwrap(),
            1e-9,
            1e-9,
            false
        )?);
    }
    let grad = |x: Tensor| -> Result<Vec<Option<Tensor>>> {
        let objective = x.f_square()?.f_sum(None)?;
        crate::torch::autograd::grad(&[&objective], &[&local, &remote], &[], Default::default())
    };
    for (a, b) in grad(actual)?.into_iter().zip(grad(expected)?) {
        assert!(a.unwrap().f_allclose(&b.unwrap(), 1e-9, 1e-9, false)?);
    }
    Ok(())
}
