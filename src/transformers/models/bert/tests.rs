use std::{collections::HashMap, path::PathBuf};

use anyhow::Context;
use tch::{Cuda, no_grad};

use super::*;
use crate::transformers::{AutoConfig, AutoModel};

#[test]
fn bert_encoder_masks_tokens_and_propagates_gradients() -> Result<()> {
    let config = BertConfig {
        vocab_size: 16,
        hidden_size: 8,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        intermediate_size: 16,
        max_position_embeddings: 8,
        hidden_dropout_prob: 0.0,
        attention_probs_dropout_prob: 0.0,
        ..Default::default()
    };
    let vars = nn::VarStore::new(Device::Cpu);
    let auto = AutoModel::from_config(&vars.root(), &AutoConfig::new(config)?)?;
    assert!(
        vars.variables()
            .contains_key("encoder.layer.1.attention.self.query.weight")
    );
    let ids = Tensor::f_from_slice(&[1i64, 2, 3])?.f_reshape([1, 3])?;
    let changed = Tensor::f_from_slice(&[1i64, 2, 4])?.f_reshape([1, 3])?;
    let mask = Tensor::f_from_slice(&[1i64, 1, 0])?.f_reshape([1, 3])?;
    let options = ModelInputs {
        attention_mask: Some(&mask),
        ..Default::default()
    };
    let a = auto
        .forward_with_options(&ids, options, true)?
        .last_hidden_state;
    let b = auto
        .forward_with_options(&changed, options, true)?
        .last_hidden_state;
    assert_eq!(a.size(), [1, 3, 8]);
    assert!(
        a.f_narrow(1, 0, 2)?
            .f_allclose(&b.f_narrow(1, 0, 2)?, 1e-6, 1e-6, false)?
    );
    a.f_get(0)?.f_get(0)?.f_get(0)?.f_backward()?;
    let grad = vars.variables()["embeddings.word_embeddings.weight"].f_grad()?;
    assert!(grad.defined() && grad.f_abs()?.f_sum(None)?.f_double_value(&[])? > 0.0);
    Ok(())
}

#[test]
#[ignore = "requires a local fixture from python/tests/tinybert_reference.py"]
fn loads_tinybert_and_matches_pytorch() -> Result<()> {
    let folder = std::env::var_os("TRAINKIT_TINYBERT_SNAPSHOT")
        .map(PathBuf::from)
        .context("TRAINKIT_TINYBERT_SNAPSHOT must point to the converted TinyBERT fixture")?;
    let tensors: HashMap<_, _> = Tensor::read_safetensors(folder.join("reference.safetensors"))?
        .into_iter()
        .collect();
    for device in [
        Some(Device::Cpu),
        Cuda::is_available().then_some(Device::Cuda(0)),
    ]
    .into_iter()
    .flatten()
    {
        let (vars, bert) = BertModel::from_pretrained(&folder, device)?;
        let (_, auto) = AutoModel::from_pretrained(&folder, device)?;
        assert_eq!(bert.config().num_hidden_layers, 4);
        assert_eq!(bert.config().hidden_size, 312);
        assert_eq!(vars.variables().len(), 71);
        let ids = tensors["input_ids"].f_to_device(device)?;
        let mask = tensors["attention_mask"].f_to_device(device)?;
        let types = tensors["token_type_ids"].f_to_device(device)?;
        let options = ModelInputs {
            attention_mask: Some(&mask),
            token_type_ids: Some(&types),
            ..Default::default()
        };
        let output = no_grad(|| bert.forward_with_options(&ids, options, false))?;
        let hidden = no_grad(|| auto.forward_with_options(&ids, options, false))?.last_hidden_state;
        assert_eq!(output.last_hidden_state.size(), [2, 6, 312]);
        assert_eq!(output.pooler_output.as_ref().unwrap().size(), [2, 312]);
        for (name, result) in [
            ("last_hidden_state", &output.last_hidden_state),
            ("pooler_output", output.pooler_output.as_ref().unwrap()),
            ("last_hidden_state", &hidden),
        ] {
            let reference = tensors[name].f_to_device(device)?;
            let delta = result
                .f_sub(&reference)?
                .f_abs()?
                .f_max()?
                .f_double_value(&[])?;
            println!("TinyBERT {device:?} {name} max abs error {delta:.8e}");
            ensure!(
                result.f_allclose(&reference, 2e-5, 2e-5, false)?,
                "{device:?} {name} mismatch"
            );
        }
    }
    Ok(())
}
