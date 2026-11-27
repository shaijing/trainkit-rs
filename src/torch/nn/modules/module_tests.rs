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
