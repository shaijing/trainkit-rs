use std::{collections::HashMap, path::PathBuf};

use anyhow::Context;
use tch::no_grad;

use super::*;
use crate::transformers::{
    AutoConfig, AutoModel, AutoModelForCausalLm, AutoModelForQuestionAnswering,
    AutoModelForTokenClassification, AutoRegistry,
    generation::GenerationOptions,
    models::auto::{
        QuestionAnsweringInputs, SequenceClassificationInputs, TokenClassificationInputs,
    },
};

fn tiny(types: Vec<AttentionType>) -> GptNeoConfig {
    GptNeoConfig {
        vocab_size: 17,
        hidden_size: 8,
        num_heads: 2,
        num_layers: types.len(),
        attention_types: Some(vec![(types, 1)]),
        max_position_embeddings: 8,
        window_size: 2,
        pad_token_id: Some(0),
        ..Default::default()
    }
}

fn ids(values: &[i64]) -> Result<Tensor> {
    Ok(Tensor::f_from_slice(values)?.f_reshape([1, -1])?)
}

#[test]
fn config_registers_all_gpt_neo_tasks_and_validates_patterns() -> Result<()> {
    assert_eq!(GptNeoConfig::default().attention_layers()?.len(), 24);
    let mut bad = tiny(vec![AttentionType::Local]);
    bad.num_layers = 2;
    assert!(AutoConfig::new(bad).is_err());
    let mut registry = AutoRegistry::empty();
    registry.register(REGISTRATION)?;
    let cfg = registry.config_for_model(
        "gpt_neo",
        serde_json::json!({
            "hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 2,
            "vocab_size": 17, "max_position_embeddings": 8, "pad_token_id": 0,
            "attention_types": [[["global", "local"], 1]]
        })
        .as_object()
        .unwrap()
        .clone(),
    )?;
    assert_eq!(
        cfg.downcast_ref::<GptNeoConfig>()
            .unwrap()
            .attention_layers()?,
        [AttentionType::Global, AttentionType::Local]
    );

    let input = ids(&[4, 3, 2, 0])?;
    let vars = nn::VarStore::new(Device::Cpu);
    let sequence = registry.build_sequence_classification(&vars.root(), &cfg)?;
    let output = sequence.forward_with_options(
        &input,
        SequenceClassificationInputs {
            labels: Some(&Tensor::f_from_slice(&[1i64])?),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 2]);
    output.loss.unwrap().f_backward()?;
    assert!(vars.variables()["score.weight"].f_grad()?.defined());

    let vars = nn::VarStore::new(Device::Cpu);
    let token = AutoModelForTokenClassification::from_config(&vars.root(), &cfg)?;
    let output = token.forward_with_options(
        &input,
        TokenClassificationInputs {
            labels: Some(&ids(&[0, 1, 0, -100])?),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 4, 2]);
    assert!(output.loss.unwrap().f_double_value(&[])?.is_finite());

    let vars = nn::VarStore::new(Device::Cpu);
    let qa = AutoModelForQuestionAnswering::from_config(&vars.root(), &cfg)?;
    let position = Tensor::f_from_slice(&[1i64])?;
    let output = qa.forward_with_options(
        &input,
        QuestionAnsweringInputs {
            start_positions: Some(&position),
            end_positions: Some(&position),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.start_logits.size(), [1, 4]);
    assert_eq!(output.end_logits.size(), [1, 4]);
    assert!(output.loss.unwrap().f_double_value(&[])?.is_finite());
    Ok(())
}

#[test]
fn local_attention_discards_outside_window_and_cached_chunks_match() -> Result<()> {
    let prefix = ids(&[1, 3, 5, 7])?;
    let changed = ids(&[2, 3, 5, 7])?;
    let vars = nn::VarStore::new(Device::Cpu);
    let model = GptNeoModel::new(&vars.root(), tiny(vec![AttentionType::Local]))?;
    let first = model.forward_t(&prefix, false)?.f_select(1, -1)?;
    let second = model.forward_t(&changed, false)?.f_select(1, -1)?;
    assert!(first.f_equal(&second)?);

    let dir = tempfile::tempdir()?;
    let cfg = AutoConfig::new(tiny(vec![AttentionType::Global, AttentionType::Local]))?;
    let vars = nn::VarStore::new(Device::Cpu);
    let model = AutoModelForCausalLm::from_config(&vars.root(), &cfg)?;
    let output = model.forward_with_options(
        &prefix,
        CausalLmInputs {
            labels: Some(&prefix),
            ..Default::default()
        },
        true,
    )?;
    output.loss.unwrap().f_backward()?;
    assert!(!vars.variables().contains_key("lm_head.weight"));
    assert!(
        vars.variables()["transformer.wte.weight"]
            .f_grad()?
            .f_abs()?
            .f_sum(None)?
            .f_double_value(&[])?
            > 0.0
    );
    model.save_pretrained(dir.path(), &vars)?;
    let (_, model) = AutoModelForCausalLm::from_pretrained(dir.path(), Device::Cpu)?;
    let full = model.forward_t(&prefix, false)?;
    assert!(full.f_equal(&output.logits)?);
    let prefill = model.forward_cached(&prefix.f_narrow(1, 0, 2)?, Default::default(), None)?;
    let tail = model.forward_cached(
        &prefix.f_narrow(1, 2, 2)?,
        Default::default(),
        Some(&prefill.cache),
    )?;
    assert_eq!(tail.cache.sequence_length()?, 4);
    assert!(
        tail.logits
            .f_allclose(&full.f_narrow(1, 2, 2)?, 1e-6, 1e-6, false)?
    );
    Ok(())
}

#[test]
#[ignore = "requires a snapshot from python/tests/gpt_neo_reference.py"]
fn gpt_neo_matches_python_checkpoint_and_generation() -> Result<()> {
    let dir = std::env::var_os("TRAINKIT_GPT_NEO_SNAPSHOT")
        .map(PathBuf::from)
        .context("set TRAINKIT_GPT_NEO_SNAPSHOT to the GPT-Neo fixture directory")?;
    let data: HashMap<_, _> = Tensor::read_safetensors(dir.join("reference.safetensors"))?
        .into_iter()
        .collect();
    let options = ModelInputs {
        attention_mask: Some(&data["attention_mask"]),
        token_type_ids: Some(&data["token_type_ids"]),
        ..Default::default()
    };
    let (_, backbone) = AutoModel::from_pretrained(&dir, Device::Cpu)?;
    let (_, lm) = AutoModelForCausalLm::from_pretrained(&dir, Device::Cpu)?;
    let output = no_grad(|| -> Result<_> {
        let backbone = backbone.forward_with_options(&data["input_ids"], options, false)?;
        let lm = lm.forward_with_options(
            &data["input_ids"],
            CausalLmInputs {
                attention_mask: options.attention_mask,
                token_type_ids: options.token_type_ids,
                labels: Some(&data["labels"]),
                ..Default::default()
            },
            false,
        )?;
        Ok((backbone, lm))
    })?;
    for (name, tensor) in [
        ("last_hidden_state", output.0.last_hidden_state),
        ("logits", output.1.logits),
        ("loss", output.1.loss.unwrap()),
    ] {
        let error = tensor
            .f_sub(&data[name])?
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?;
        println!("GPT-Neo {name} max abs error {error:.8e}");
        ensure!(
            tensor.f_allclose(&data[name], 1e-5, 1e-5, false)?,
            "{name} mismatch"
        );
    }
    let generated = lm.generate(
        &data["input_ids"],
        options.attention_mask,
        GenerationOptions {
            max_new_tokens: 3,
            ..Default::default()
        },
    )?;
    assert!(generated.f_equal(&data["generated"])?);
    Ok(())
}
