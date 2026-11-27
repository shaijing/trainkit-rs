use std::{collections::HashMap, path::PathBuf};

use anyhow::Context;
use tch::{Cuda, no_grad};

use super::*;
use crate::transformers::{
    AutoConfig, AutoLoadOptions, AutoModel, AutoModelForCausalLm, AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer,
    generation::GenerationOptions, models::auto::TokenizerOptions,
};

fn tiny() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 31,
        hidden_size: 12,
        intermediate_size: 20,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: Some(2),
        head_dim: Some(4),
        max_position_embeddings: 16,
        tie_word_embeddings: true,
        use_sliding_window: true,
        sliding_window: Some(2),
        layer_types: Some(vec![
            AttentionType::FullAttention,
            AttentionType::SlidingAttention,
        ]),
        pad_token_id: Some(0),
        ..Default::default()
    }
}

#[test]
fn qwen3_registers_tasks_and_compact_cache_matches_full_gqa() -> Result<()> {
    let cfg = AutoConfig::new(tiny())?;
    let ids = Tensor::f_from_slice(&[1i64, 3, 5, 7])?.f_reshape([1, 4])?;
    let vars = nn::VarStore::new(Device::Cpu);
    let model = AutoModelForCausalLm::from_config(&vars.root(), &cfg)?;
    let output = model.forward_with_options(
        &ids,
        CausalLmInputs {
            labels: Some(&ids),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 4, 31]);
    output.loss.unwrap().f_backward()?;
    assert!(
        vars.variables()["model.embed_tokens.weight"]
            .grad()
            .defined()
    );
    assert!(!vars.variables().contains_key("lm_head.weight"));
    assert_eq!(
        vars.variables()["model.layers.0.self_attn.q_proj.weight"].size(),
        [16, 12]
    );
    assert_eq!(
        vars.variables()["model.layers.0.self_attn.k_proj.weight"].size(),
        [8, 12]
    );
    let prefill = model.forward_cached(&ids.f_narrow(1, 0, 2)?, Default::default(), None)?;
    let tail = model.forward_cached(
        &ids.f_narrow(1, 2, 2)?,
        Default::default(),
        Some(&prefill.cache),
    )?;
    assert_eq!(tail.cache.layers[0].key.size(), [1, 4, 2, 4]);
    assert!(
        tail.logits
            .f_allclose(&output.logits.f_narrow(1, 2, 2)?, 1e-6, 1e-6, false)?
    );

    let vars = nn::VarStore::new(Device::Cpu);
    assert_eq!(
        AutoModelForSequenceClassification::from_config(&vars.root(), &cfg)?
            .forward_t(&ids, false)?
            .size(),
        [1, 2]
    );
    let vars = nn::VarStore::new(Device::Cpu);
    assert_eq!(
        AutoModelForTokenClassification::from_config(&vars.root(), &cfg)?
            .forward_t(&ids, false)?
            .size(),
        [1, 4, 2]
    );
    assert!(vars.variables().contains_key("score.weight"));
    let vars = nn::VarStore::new(Device::Cpu);
    let (start, end) =
        AutoModelForQuestionAnswering::from_config(&vars.root(), &cfg)?.forward_t(&ids, false)?;
    assert_eq!(start.size(), [1, 4]);
    assert_eq!(end.size(), [1, 4]);
    assert!(
        vars.variables()
            .contains_key("transformer.embed_tokens.weight")
    );
    Ok(())
}

#[test]
fn qwen3_local_window_and_rope_validation() -> Result<()> {
    let mut cfg = tiny();
    cfg.num_hidden_layers = 1;
    cfg.layer_types = Some(vec![AttentionType::SlidingAttention]);
    let vars = nn::VarStore::new(Device::Cpu);
    let model = Qwen3Model::new(&vars.root(), cfg.clone())?;
    let ids = |first| Tensor::f_from_slice(&[first, 3, 5, 7])?.f_reshape([1, 4]);
    assert!(
        model
            .forward_t(&ids(1i64)?, false)?
            .f_select(1, -1)?
            .f_equal(&model.forward_t(&ids(2i64)?, false)?.f_select(1, -1)?)?
    );
    cfg.rope_parameters = Some(RopeParameters {
        rope_type: "unsupported".into(),
        rope_theta: None,
        factor: None,
        partial_rotary_factor: None,
    });
    assert!(AutoConfig::new(cfg).is_err());
    Ok(())
}

fn read_reference(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(
        Tensor::read_safetensors(path.join("reference.safetensors"))?
            .into_iter()
            .collect(),
    )
}

#[test]
#[ignore = "requires a snapshot from python/tests/qwen3_reference.py"]
fn qwen3_small_snapshot_matches_python() -> Result<()> {
    let dir = std::env::var_os("TRAINKIT_QWEN3_SMALL_SNAPSHOT")
        .map(PathBuf::from)
        .context("set TRAINKIT_QWEN3_SMALL_SNAPSHOT")?;
    let expected = read_reference(&dir)?;
    let (_, backbone) = AutoModel::from_pretrained(&dir, Device::Cpu)?;
    let (_, lm) = AutoModelForCausalLm::from_pretrained(&dir, Device::Cpu)?;
    let ids = &expected["input_ids"];
    let mask = &expected["attention_mask"];
    let _no_grad = no_grad_guard();
    let hidden = backbone
        .forward_with_options(
            ids,
            ModelInputs {
                attention_mask: Some(mask),
                ..Default::default()
            },
            false,
        )?
        .last_hidden_state;
    let logits = lm
        .forward_with_options(
            ids,
            CausalLmInputs {
                attention_mask: Some(mask),
                ..Default::default()
            },
            false,
        )?
        .logits;
    for (name, actual) in [("last_hidden_state", hidden), ("logits", logits)] {
        let diff = actual
            .f_sub(&expected[name])?
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?;
        println!("small Qwen3 {name}: max absolute error {diff:.8e}");
        assert!(
            actual.f_allclose(&expected[name], 1e-5, 1e-5, false)?,
            "{name} mismatch"
        );
    }
    let generated = lm.generate(
        ids,
        Some(mask),
        GenerationOptions {
            max_new_tokens: 3,
            ..Default::default()
        },
    )?;
    assert!(generated.f_equal(&expected["generated"])?);
    Ok(())
}

#[test]
#[ignore = "requires the official checkpoint, Python reference outputs, and CUDA"]
fn qwen3_06b_official_checkpoint_and_tokenizer() -> Result<()> {
    ensure!(
        Cuda::is_available(),
        "official Qwen3 comparison requires CUDA"
    );
    let dir = std::env::var_os("TRAINKIT_QWEN3_WEIGHTS")
        .map(PathBuf::from)
        .context("set TRAINKIT_QWEN3_WEIGHTS")?;
    let fixture = std::env::var_os("TRAINKIT_QWEN3_OFFICIAL_REFERENCE")
        .map(PathBuf::from)
        .context("set TRAINKIT_QWEN3_OFFICIAL_REFERENCE")?;
    let expected = read_reference(&fixture)?;
    let device = Device::Cuda(0);
    let tokenizer = AutoTokenizer::from_pretrained(&dir)?;
    let prompt = std::fs::read_to_string(fixture.join("prompt.txt"))?;
    let encoded = tokenizer.encode_tensors(
        &[(&prompt, None)],
        TokenizerOptions {
            add_special_tokens: false,
            ..Default::default()
        },
        device,
    )?;
    assert!(
        encoded
            .input_ids
            .f_to_device(Device::Cpu)?
            .f_equal(&expected["input_ids"])?
    );
    let mut options = AutoLoadOptions::new(device);
    options.auto_dtype = true;
    let (vars, lm) = AutoModelForCausalLm::from_pretrained_with_options(&dir, options)?;
    assert_eq!(vars.kind(), Kind::BFloat16);
    assert_eq!(
        lm.config()
            .downcast_ref::<Qwen3Config>()
            .unwrap()
            .num_hidden_layers,
        28
    );
    assert_eq!(lm.loading_info().unwrap().loaded_keys.len(), 310);
    let actual = no_grad(|| {
        lm.forward_with_options(
            &encoded.input_ids,
            CausalLmInputs {
                attention_mask: Some(&encoded.attention_mask),
                ..Default::default()
            },
            false,
        )
    })?
    .logits;
    let expected_logits = expected["logits"].f_to_device(device)?;
    let diff = actual
        .f_sub(&expected_logits)?
        .f_abs()?
        .f_max()?
        .f_double_value(&[])?;
    println!("Qwen3-0.6B BF16 CUDA logits max absolute error {diff:.8e}");
    assert!(actual.f_allclose(&expected_logits, 3e-2, 4e-2, false)?);
    let generated = lm
        .generate(
            &encoded.input_ids,
            Some(&encoded.attention_mask),
            GenerationOptions {
                max_new_tokens: 3,
                ..Default::default()
            },
        )?
        .f_to_device(Device::Cpu)?;
    assert!(generated.f_equal(&expected["generated"])?);
    Ok(())
}
