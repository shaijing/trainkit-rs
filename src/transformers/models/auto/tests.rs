use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
};

use anyhow::{Context, Result, ensure};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tch::{Device, Kind, Tensor, nn, no_grad_guard};

use super::*;
use crate::transformers::models::{bert::BertConfig, gpt2::Gpt2Config};

fn gpt2() -> Gpt2Config {
    Gpt2Config {
        vocab_size: 11,
        n_positions: 8,
        n_embd: 8,
        n_layer: 1,
        n_head: 2,
        resid_pdrop: 0.0,
        embd_pdrop: 0.0,
        attn_pdrop: 0.0,
        tie_word_embeddings: false,
        ..Default::default()
    }
}

#[test]
fn auto_factories_load_sharded_gpt2_and_reuse_backbone() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path();
    let mut raw = serde_json::to_value(gpt2())?;
    raw["architectures"] = json!(["GPT2LMHeadModel"]);
    raw["custom_metadata"] = json!({"revision": "local"});
    let config_path = path.join("config.json");
    fs::write(&config_path, serde_json::to_vec(&raw)?)?;
    let config = AutoConfig::from_pretrained(&config_path)?;
    assert_eq!(config.model_type(), "gpt2");
    assert_eq!(config.downcast_ref::<Gpt2Config>().unwrap().vocab_size, 11);
    assert_eq!(config.as_json(), &raw);

    let store = nn::VarStore::new(Device::Cpu);
    let model = AutoModelForCausalLm::from_config(&store.root(), &config)?;
    let ids = Tensor::f_from_slice(&[1i64, 3, 2])?.f_reshape([1, 3])?;
    let logits = model.forward_t(&ids, false)?;
    let mut variables: Vec<_> = store.variables().into_iter().collect();
    variables.sort_by(|a, b| a.0.cmp(&b.0));

    let shards = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let midpoint = variables.len() / 2;
    let mut weight_map = BTreeMap::new();
    for (file, tensors) in shards
        .into_iter()
        .zip([&variables[..midpoint], &variables[midpoint..]])
    {
        Tensor::write_safetensors(tensors, path.join(file))?;
        weight_map.extend(
            tensors
                .iter()
                .map(|(name, _)| (name.clone(), file.to_owned())),
        );
    }
    let index_path = path.join("model.safetensors.index.json");
    fs::write(
        &index_path,
        serde_json::to_vec(&json!({ "weight_map": &weight_map }))?,
    )?;

    let (loaded_vars, loaded) = AutoModelForCausalLm::from_pretrained(path, Device::Cpu)?;
    let loaded_logits = loaded.forward_with_options(
        &ids,
        CausalLmInputs {
            labels: Some(&ids),
            ..Default::default()
        },
        true,
    )?;
    assert!(loaded_logits.logits.f_equal(&logits)?);
    loaded_logits.loss.unwrap().f_backward()?;
    assert!(
        loaded_vars.variables()["transformer.wte.weight"]
            .grad()
            .defined()
    );

    let (backbone_vars, backbone) = AutoModel::from_pretrained(path, Device::Cpu)?;
    assert!(!backbone_vars.variables().contains_key("lm_head.weight"));
    assert!(
        backbone_vars.variables()["wte.weight"]
            .f_equal(&store.variables()["transformer.wte.weight"])?
    );
    let hidden = backbone.forward_t(&ids, false)?;
    assert_eq!(hidden.size(), [1, 3, 8]);
    let rebuilt_logits = hidden.f_linear(&store.variables()["lm_head.weight"], None::<&Tensor>)?;
    assert!(rebuilt_logits.f_equal(&logits)?);

    weight_map.insert("lm_head.weight".into(), "../outside.safetensors".into());
    fs::write(
        index_path,
        serde_json::to_vec(&json!({ "weight_map": weight_map }))?,
    )?;
    let error = AutoModelForCausalLm::from_pretrained(path, Device::Cpu).unwrap_err();
    assert!(format!("{error:#}").contains("invalid checkpoint shard filename"));
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TinyConfig {
    multiplier: f64,
}

impl ModelConfig for TinyConfig {
    const MODEL_TYPE: &'static str = "test_tiny";
    fn validate(&self) -> Result<()> {
        ensure!(self.multiplier.is_finite(), "invalid multiplier");
        Ok(())
    }
}

#[derive(Debug)]
struct TinyModel(Tensor);

impl TinyModel {
    fn new(path: &nn::Path<'_>, config: TinyConfig) -> Result<Self> {
        Ok(Self(path.f_var(
            "weight",
            &[],
            nn::Init::Const(config.multiplier),
        )?))
    }
}

impl BaseModel for TinyModel {
    fn forward(
        &self,
        ids: &Tensor,
        _options: ModelInputs<'_>,
        _train: bool,
    ) -> Result<BaseModelOutput> {
        Ok(BaseModelOutput {
            last_hidden_state: ids.f_mul(&self.0)?,
        })
    }
}

#[test]
fn registry_supports_new_config_and_task_without_global_state() -> Result<()> {
    let mut registry = AutoRegistry::default();
    assert!(
        registry
            .config_from_json(json!({"model_type": "test_tiny"}))
            .is_err()
    );
    assert!(
        registry
            .config_from_json(json!({"architectures": ["GPT2Model"]}))
            .is_err()
    );
    assert!(
        registry
            .config_from_json(json!({"model_type": "gpt2", "n_head": 0}))
            .is_err()
    );
    assert!(
        registry
            .register_model::<TinyConfig, TinyModel>(TinyModel::new, None)
            .is_err()
    );
    registry.register_config::<TinyConfig>()?;
    assert!(registry.register_config::<TinyConfig>().is_err());
    registry.register_model::<TinyConfig, TinyModel>(TinyModel::new, None)?;
    assert!(
        registry
            .register_model::<TinyConfig, TinyModel>(TinyModel::new, None)
            .is_err()
    );

    let config = AutoConfig::new(TinyConfig { multiplier: 2.0 })?;
    assert_eq!(config.as_json()["model_type"], TinyConfig::MODEL_TYPE);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = registry.build_model(&vs.root(), &config)?;
    assert!(registry.build_causal_lm(&vs.root(), &config).is_err());
    let ids = Tensor::f_from_slice(&[1i64, 2])?;
    assert!(
        model
            .forward_t(&ids, false)?
            .f_equal(&Tensor::f_from_slice(&[2.0f32, 4.0])?)?
    );

    let temp = tempfile::tempdir()?;
    fs::write(
        temp.path().join("config.json"),
        serde_json::to_vec(config.as_json())?,
    )?;
    let _guard = no_grad_guard();
    let _ = vs.variables()["weight"].shallow_clone().f_fill_(3.0)?;
    let weights: Vec<_> = vs.variables().into_iter().collect();
    Tensor::write_safetensors(&weights, temp.path().join("model.safetensors"))?;
    let (_, loaded) = registry.load_model(temp.path(), Device::Cpu)?;
    assert!(
        loaded
            .forward_t(&ids, false)?
            .f_equal(&Tensor::f_from_slice(&[3.0f32, 6.0])?)?
    );
    assert_eq!(vs.variables()["weight"].kind(), Kind::Float);
    Ok(())
}

#[test]
fn auto_tokenizer_loads_bert_vocab_encodes_pairs_and_builds_tensors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("config.json"), r#"{"model_type":"bert"}"#)?;
    fs::write(
        dir.path().join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n##s\n!\n",
    )?;
    let tokenizer = AutoTokenizer::from_pretrained(dir.path())?;
    let pair = tokenizer.encode("Héllo worlds!", Some("hello"), TokenizerOptions::default())?;
    assert_eq!(pair.get_ids(), [2, 5, 6, 7, 8, 3, 5, 3]);
    assert_eq!(pair.get_type_ids(), [0, 0, 0, 0, 0, 0, 1, 1]);
    assert_eq!(
        tokenizer.decode(pair.get_ids(), true)?,
        "hello worlds! hello"
    );
    let options = TokenizerOptions {
        padding: TokenizerPadding::Longest,
        ..Default::default()
    };
    let batch = tokenizer.encode_tensors(
        &[("hello", None), ("hello worlds!", None)],
        options,
        Device::Cpu,
    )?;
    assert_eq!(batch.input_ids.size(), [2, 6]);
    assert_eq!(
        Vec::<i64>::try_from(batch.input_ids.f_get(0)?)?,
        [2, 5, 3, 0, 0, 0]
    );
    assert_eq!(
        Vec::<i64>::try_from(batch.attention_mask.f_get(0)?)?,
        [1, 1, 1, 0, 0, 0]
    );
    let short = tokenizer.encode(
        "hello worlds!",
        None,
        TokenizerOptions {
            max_length: Some(4),
            ..Default::default()
        },
    )?;
    assert_eq!(short.get_ids(), [2, 5, 6, 3]);
    assert!(
        tokenizer
            .encode(
                "hello",
                Some("world"),
                TokenizerOptions {
                    max_length: Some(2),
                    ..Default::default()
                }
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn auto_tokenizer_loads_gpt2_bpe_assets_and_tokenizer_json() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("config.json"), r#"{"model_type":"gpt2"}"#)?;
    fs::write(
        dir.path().join("vocab.json"),
        r#"{"<|endoftext|>":0,"h":1,"i":2,"hi":3}"#,
    )?;
    fs::write(dir.path().join("merges.txt"), "#version: 0.2\nh i\n")?;
    let tokenizer = AutoTokenizer::from_pretrained(dir.path())?;
    let encoded = tokenizer.encode("hi", None, TokenizerOptions::default())?;
    assert_eq!(encoded.get_ids(), [3]);
    assert_eq!(tokenizer.decode(&[0, 3], true)?, "hi");
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"add_bos_token":true}"#,
    )?;
    let tokenizer = AutoTokenizer::from_pretrained(dir.path())?;
    assert_eq!(
        tokenizer.encode("hi", None, Default::default())?.get_ids(),
        [0, 3]
    );

    let file = dir.path().join("tokenizer.json");
    let model = tokenizers::models::bpe::BPE::from_file(
        dir.path().join("vocab.json").to_str().unwrap(),
        dir.path().join("merges.txt").to_str().unwrap(),
    )
    .build()
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenizers::Tokenizer::new(model)
        .save(&file, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    assert_eq!(
        AutoTokenizer::from_pretrained(file)?
            .encode("hi", None, Default::default())?
            .get_ids(),
        [3]
    );
    Ok(())
}

#[test]
fn auto_tasks_load_bert_heads_and_honor_dtype_and_config_overrides() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let config_path = temp.path().join("config.json");
    let config = AutoConfig::for_model(
        "bert",
        json!({
            "vocab_size": 9, "hidden_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 2, "intermediate_size": 12, "max_position_embeddings": 8,
            "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
            "id2label": {"0": "a", "1": "b", "2": "c"},
        })
        .as_object()
        .unwrap()
        .clone(),
    )?;
    fs::write(&config_path, serde_json::to_vec(config.as_json())?)?;
    let overrides = json!({"classifier_dropout": 0.0, "unrecognized": 3})
        .as_object()
        .unwrap()
        .clone();
    let (overridden, unused) = AutoConfig::from_pretrained_with_overrides(temp.path(), overrides)?;
    assert_eq!(
        overridden
            .downcast_ref::<BertConfig>()
            .unwrap()
            .classifier_dropout,
        Some(0.0)
    );
    assert_eq!(unused["unrecognized"], 3);

    let ids = Tensor::f_from_slice(&[1i64, 2, 3])?.f_reshape([1, 3])?;
    let vars = nn::VarStore::new(Device::Cpu);
    let lm = AutoModelForMaskedLm::from_config(&vars.root(), &config)?;
    let params = vars.variables();
    assert!(!params.contains_key("cls.predictions.decoder.weight"));
    let weights: Vec<_> = params
        .into_iter()
        .map(|(name, tensor)| {
            let name = if name == "cls.predictions.bias" {
                "cls.predictions.decoder.bias".into()
            } else {
                name
            };
            (name, tensor)
        })
        .collect();
    let weights_path = temp.path().join("model.safetensors");
    Tensor::write_safetensors(&weights, &weights_path)?;
    let (_, restored) = AutoModelForMaskedLm::from_pretrained(temp.path(), Device::Cpu)?;
    assert!(
        lm.forward_t(&ids, false)?
            .f_equal(&restored.forward_t(&ids, false)?)?
    );
    let output = lm.forward_with_options(
        &ids,
        MaskedLmInputs {
            labels: Some(&ids),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 3, 9]);
    output.loss.unwrap().f_backward()?;
    assert!(
        vars.variables()["bert.embeddings.word_embeddings.weight"]
            .grad()
            .defined()
    );

    let vars = nn::VarStore::new(Device::Cpu);
    let classifier = AutoModelForSequenceClassification::from_config(&vars.root(), &config)?;
    let output = classifier.forward_with_options(
        &ids,
        SequenceClassificationInputs {
            labels: Some(&Tensor::f_from_slice(&[1i64])?),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 3]);
    output.loss.unwrap().f_backward()?;
    assert!(vars.variables()["classifier.weight"].grad().defined());
    Tensor::write_safetensors(
        &vars.variables().into_iter().collect::<Vec<_>>(),
        weights_path,
    )?;
    let mut options = AutoLoadOptions::new(Device::Cpu);
    options.kind = Some(Kind::Double);
    options
        .config_overrides
        .insert("classifier_dropout".into(), json!(0.0));
    let (store, loaded) =
        AutoModelForSequenceClassification::from_pretrained_with_options(temp.path(), options)?;
    assert_eq!(store.variables()["classifier.weight"].kind(), Kind::Double);
    assert_eq!(loaded.forward_t(&ids, false)?.kind(), Kind::Double);
    assert!(loaded.forward_t(&ids, false)?.f_allclose(
        &output.logits.f_to_kind(Kind::Double)?,
        1e-5,
        1e-5,
        false
    )?);
    Ok(())
}

#[test]
#[ignore = "requires a local fixture from python/tests/tinybert_reference.py"]
fn tinybert_auto_tokenizer_and_masked_lm_match_python() -> Result<()> {
    let folder = std::env::var_os("TRAINKIT_TINYBERT_SNAPSHOT")
        .map(std::path::PathBuf::from)
        .context("set TRAINKIT_TINYBERT_SNAPSHOT to the fixture directory")?;
    let reference: HashMap<_, _> =
        Tensor::read_safetensors(folder.join("masked_lm_reference.safetensors"))?
            .into_iter()
            .collect();
    let tokenizer = AutoTokenizer::from_pretrained(&folder)?;
    let batch = tokenizer.encode_tensors(
        &[
            ("Héllo world!", Some("This is TinyBERT.")),
            ("A test", Some("Masked language modelling.")),
        ],
        TokenizerOptions {
            padding: TokenizerPadding::Longest,
            ..Default::default()
        },
        Device::Cpu,
    )?;
    assert!(batch.input_ids.f_equal(&reference["input_ids"])?);
    assert!(batch.attention_mask.f_equal(&reference["attention_mask"])?);
    assert!(batch.token_type_ids.f_equal(&reference["token_type_ids"])?);
    let (_, model) = AutoModelForMaskedLm::from_pretrained(folder, Device::Cpu)?;
    let output = tch::no_grad(|| {
        model.forward_with_options(
            &batch.input_ids,
            MaskedLmInputs {
                model: ModelInputs {
                    attention_mask: Some(&batch.attention_mask),
                    token_type_ids: Some(&batch.token_type_ids),
                    ..Default::default()
                },
                labels: None,
            },
            false,
        )
    })?;
    let delta = output
        .logits
        .f_sub(&reference["logits"])?
        .f_abs()?
        .f_max()?
        .f_double_value(&[])?;
    println!("TinyBERT AutoTokenizer IDs match; masked LM max absolute error {delta:.8e}");
    assert!(
        output
            .logits
            .f_allclose(&reference["logits"], 2e-5, 2e-5, false)?
    );
    Ok(())
}

#[test]
fn tokenizer_metadata_prioritizes_explicit_classes_and_reuses_family_aliases() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    fs::write(
        path.join("vocab.txt"),
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhi\n",
    )?;
    fs::write(
        path.join("vocab.json"),
        r#"{"<|endoftext|>":0,"h":1,"i":2,"hi":3}"#,
    )?;
    fs::write(path.join("merges.txt"), "#version: 0.2\nh i\n")?;
    assert!(
        format!("{:#}", AutoTokenizer::from_pretrained(path).unwrap_err()).contains("ambiguous")
    );

    let config = path.join("config.json");
    let settings = path.join("tokenizer_config.json");
    let ids = |expected: &[u32]| -> Result<()> {
        let tokenizer = AutoTokenizer::from_pretrained(path)?;
        assert_eq!(
            tokenizer
                .encode("hi", None, TokenizerOptions::default())?
                .get_ids(),
            expected
        );
        Ok(())
    };
    fs::write(&config, r#"{"model_type":"electra"}"#)?;
    ids(&[2, 5, 3])?;
    fs::write(&settings, r#"{"tokenizer_class":"GPT2TokenizerFast"}"#)?;
    ids(&[3])?;

    fs::write(
        &config,
        r#"{"model_type":"gptj","tokenizer_class":"BertTokenizer"}"#,
    )?;
    ids(&[3])?;
    fs::remove_file(&settings)?;
    ids(&[2, 5, 3])?;
    fs::write(&config, r#"{"model_type":"gptj"}"#)?;
    ids(&[3])?;

    fs::remove_file(path.join("vocab.json"))?;
    let error = AutoTokenizer::from_pretrained(path).unwrap_err();
    assert!(format!("{error:#}").contains("GPT2Tokenizer requires vocab.json, merges.txt"));
    Ok(())
}

#[test]
fn auto_generation_reuses_kv_cache_and_matches_full_logits() -> Result<()> {
    use crate::transformers::generation::GenerationOptions;
    let store = nn::VarStore::new(Device::Cpu);
    let config = AutoConfig::new(gpt2())?;
    let model = AutoModelForCausalLm::from_config(&store.root(), &config)?;
    let ids = Tensor::f_from_slice(&[1i64, 2, 3, 4])?.f_reshape([1, 4])?;
    let mask = Tensor::f_from_slice(&[0i64, 1, 1, 1])?.f_reshape([1, 4])?;
    let full = model
        .forward_with_options(
            &ids,
            CausalLmInputs {
                attention_mask: Some(&mask),
                ..Default::default()
            },
            false,
        )?
        .logits;
    let prompt = ids.f_narrow(1, 0, 2)?;
    let first = model.forward_cached(
        &prompt,
        ModelInputs {
            attention_mask: Some(&mask.f_narrow(1, 0, 2)?),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(first.cache.sequence_length()?, 2);
    let tail = ids.f_narrow(1, 2, 2)?;
    let second = model.forward_cached(
        &tail,
        ModelInputs {
            attention_mask: Some(&mask),
            ..Default::default()
        },
        Some(&first.cache),
    )?;
    assert_eq!(second.cache.sequence_length()?, 4);
    assert!(
        second
            .logits
            .f_allclose(&full.f_narrow(1, 2, 2)?, 1e-6, 1e-6, false)?
    );

    let generated = model.generate(
        &prompt,
        None,
        GenerationOptions {
            max_new_tokens: 3,
            ..Default::default()
        },
    )?;
    let mut expected = prompt.shallow_clone();
    for _ in 0..3 {
        let logits = model.forward_t(&expected, false)?;
        let next = logits.f_select(1, -1)?.f_argmax(-1, true)?;
        expected = Tensor::f_cat(&[expected, next], 1)?;
    }
    assert!(generated.f_equal(&expected)?);
    let eos = expected.f_int64_value(&[0, 2])?;
    let stopped = model.generate(
        &prompt,
        None,
        GenerationOptions {
            eos_token_id: Some(eos),
            ..Default::default()
        },
    )?;
    assert_eq!(stopped.size(), [1, 3]);
    let sampled = model.generate(
        &prompt,
        None,
        GenerationOptions {
            max_new_tokens: 3,
            temperature: Some(1.0),
            top_k: Some(1),
            ..Default::default()
        },
    )?;
    assert!(sampled.f_equal(&expected)?);
    Ok(())
}

#[test]
fn auto_qa_and_token_classification_load_named_tasks() -> Result<()> {
    let config = AutoConfig::new(BertConfig {
        vocab_size: 19,
        hidden_size: 8,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        intermediate_size: 12,
        max_position_embeddings: 8,
        attention_probs_dropout_prob: 0.0,
        hidden_dropout_prob: 0.0,
        ..Default::default()
    })?;
    let ids = Tensor::f_from_slice(&[1i64, 2, 3])?.f_reshape([1, 3])?;
    let temp = tempfile::tempdir()?;
    let vars = nn::VarStore::new(Device::Cpu);
    let qa = AutoModelForQuestionAnswering::from_config(&vars.root(), &config)?;
    let (start, end) = qa.forward_t(&ids, false)?;
    assert_eq!(start.size(), [1, 3]);
    let answer = Tensor::f_from_slice(&[1i64])?;
    qa.forward_with_options(
        &ids,
        QuestionAnsweringInputs {
            start_positions: Some(&answer),
            end_positions: Some(&answer),
            ..Default::default()
        },
        true,
    )?
    .loss
    .unwrap()
    .f_backward()?;
    assert!(vars.variables()["qa_outputs.weight"].grad().defined());
    qa.save_pretrained(temp.path(), &vars)?;
    let (_, loaded) = AutoModelForQuestionAnswering::from_pretrained(temp.path(), Device::Cpu)?;
    let (loaded_start, loaded_end) = loaded.forward_t(&ids, false)?;
    assert!(loaded_start.f_equal(&start)? && loaded_end.f_equal(&end)?);

    let vars = nn::VarStore::new(Device::Cpu);
    let model = AutoModelForTokenClassification::from_config(&vars.root(), &config)?;
    let labels = Tensor::f_from_slice(&[1i64, 0, -100])?.f_reshape([1, 3])?;
    let output = model.forward_with_options(
        &ids,
        TokenClassificationInputs {
            labels: Some(&labels),
            ..Default::default()
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 3, 2]);
    output.loss.unwrap().f_backward()?;
    assert!(vars.variables()["classifier.weight"].grad().defined());
    model.save_pretrained(temp.path(), &vars)?;
    let (_, loaded) = AutoModelForTokenClassification::from_pretrained(temp.path(), Device::Cpu)?;
    assert!(loaded.forward_t(&ids, false)?.f_equal(&output.logits)?);
    Ok(())
}

#[test]
fn auto_resolves_cached_revision_and_selects_registered_architecture_and_dtype() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let repo = temp.path().join("models--owner--tiny");
    let commit = "d".repeat(40);
    let root = repo.join("snapshots").join(&commit).join("encoder");
    fs::create_dir_all(&root)?;
    fs::create_dir_all(repo.join("refs"))?;
    fs::write(repo.join("refs/main"), &commit)?;
    let mut registry = AutoRegistry::empty();
    registry.register_config::<TinyConfig>()?;
    registry.register_model::<TinyConfig, TinyModel>(TinyModel::new, None)?;
    registry.register_model_architecture::<TinyConfig, TinyModel>(
        Some("DoubleTiny"),
        |path, mut config| {
            config.multiplier *= 2.0;
            TinyModel::new(path, config)
        },
        None,
        &[],
    )?;
    let config = registry.config_from_json(json!({
        "model_type": "test_tiny", "multiplier": 2.0, "architectures": ["unknown", "DoubleTiny"],
    }))?;
    let mut vars = nn::VarStore::new(Device::Cpu);
    vars.set_kind(Kind::Double);
    let model = registry.build_model(&vars.root(), &config)?;
    let ids = Tensor::f_from_slice(&[2.0f64])?;
    assert_eq!(model.forward_t(&ids, false)?.f_double_value(&[0])?, 8.0);
    // Write weights directly so dtype auto-loading must read the header.
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config.as_json())?,
    )?;
    Tensor::write_safetensors(
        &vars.variables().into_iter().collect::<Vec<_>>(),
        root.join("model.safetensors"),
    )?;
    let mut hub = HubSnapshot::new("owner/tiny");
    hub.subfolder = "encoder".into();
    hub.cache_dir = Some(temp.path().into());
    hub.offline = true;
    let source = ModelSource::Hub(hub.clone());
    let snapshot = source.resolve(SnapshotAssets::Model)?;
    assert_eq!(snapshot.commit.as_deref(), Some(commit.as_str()));
    let mut options = AutoLoadOptions::new(Device::Cpu);
    options.auto_dtype = true;
    let (loaded, restored) = registry.load_model_with_options(&snapshot.directory, options)?;
    assert_eq!(loaded.variables()["weight"].kind(), Kind::Double);
    assert_eq!(restored.forward_t(&ids, false)?.f_double_value(&[0])?, 8.0);
    hub.revision = "unknown".into();
    assert!(
        ModelSource::Hub(hub)
            .resolve(SnapshotAssets::Model)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires a local fixture from python/tests/tinybert_reference.py"]
fn tinybert_initializes_new_classifier_and_exports_to_python() -> Result<()> {
    let folder = std::env::var_os("TRAINKIT_TINYBERT_SNAPSHOT")
        .map(std::path::PathBuf::from)
        .context("set TRAINKIT_TINYBERT_SNAPSHOT to the fixture directory")?;
    let source = ModelSource::Local(folder.clone());
    let snapshot = source.resolve(SnapshotAssets::All)?;
    let mut options = AutoLoadOptions::new(Device::Cpu);
    options.auto_dtype = true;
    options
        .config_overrides
        .insert("num_labels".into(), json!(3));
    let strict =
        AutoModelForSequenceClassification::from_source(&source, options.clone()).unwrap_err();
    let error = strict.downcast_ref::<CheckpointLoadError>().unwrap();
    assert_eq!(
        error.info.missing_keys,
        ["classifier.bias", "classifier.weight"]
    );
    options.loading_policy = LoadingPolicy::InitializeTaskHead;
    let (vars, model) = AutoModelForSequenceClassification::from_source(&source, options.clone())?;
    let info = model.loading_info().unwrap();
    assert_eq!(
        info.initialized_keys,
        ["classifier.bias", "classifier.weight"]
    );
    assert!(info.aliases.is_empty());
    assert!(info.mismatched_keys.is_empty());
    let (backbone, _) = AutoModel::from_pretrained(&snapshot.directory, Device::Cpu)?;
    let params = vars.variables();
    assert_eq!(info.loaded_keys.len(), 71);
    for (name, tensor) in backbone.variables() {
        assert!(tensor.f_equal(&params[&format!("bert.{name}")])?);
    }
    let tokenizer = AutoTokenizer::from_source(&source)?;
    let encoded =
        tokenizer.encode_tensors(&[("Hello world!", None)], Default::default(), Device::Cpu)?;
    let inputs = ModelInputs {
        attention_mask: Some(&encoded.attention_mask),
        ..Default::default()
    };
    let output = model.forward_with_options(
        &encoded.input_ids,
        SequenceClassificationInputs {
            model: inputs,
            labels: Some(&Tensor::f_from_slice(&[1i64])?),
        },
        true,
    )?;
    assert_eq!(output.logits.size(), [1, 3]);
    output.loss.unwrap().f_backward()?;
    assert!(vars.variables()["classifier.weight"].grad().defined());

    let dir = tempfile::tempdir()?;
    save_pretrained_with_tokenizer(dir.path(), model.config(), &vars, &tokenizer)?;
    let (_, restored) =
        AutoModelForSequenceClassification::from_pretrained(dir.path(), Device::Cpu)?;
    let logits = restored
        .forward_with_options(
            &encoded.input_ids,
            SequenceClassificationInputs {
                model: inputs,
                labels: None,
            },
            false,
        )?
        .logits;
    assert!(
        AutoTokenizer::from_pretrained(dir.path())?
            .encode("Hello world!", None, Default::default())?
            .get_ids()
            .iter()
            .map(|&n| i64::from(n))
            .eq(Vec::<i64>::try_from(encoded.input_ids.f_get(0)?)?)
    );
    Tensor::write_safetensors(
        &[("logits", logits)],
        dir.path().join("rust_reference.safetensors"),
    )?;
    let output = std::process::Command::new(".venv/bin/python").args(["-I", "-c", r#"
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer
path = Path(sys.argv[1])
model, info = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, output_loading_info=True)
assert not info["missing_keys"] and not info["mismatched_keys"], info
encoded = AutoTokenizer.from_pretrained(path, local_files_only=True)("Hello world!", return_tensors="pt")
with torch.no_grad():
    torch.testing.assert_close(model(**encoded).logits, load_file(path / "rust_reference.safetensors")["logits"])
"#]).arg(dir.path()).output()?;
    ensure!(
        output.status.success(),
        "Python round trip failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    options
        .config_overrides
        .insert("num_labels".into(), json!(2));
    let (_, resized) =
        AutoModelForSequenceClassification::from_pretrained_with_options(dir.path(), options)?;
    assert_eq!(resized.loading_info().unwrap().mismatched_keys.len(), 2);
    Ok(())
}

#[test]
#[ignore = "performs an HTTPS request to Hugging Face Hub"]
fn downloads_public_hub_config_at_an_immutable_revision() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut hub = HubSnapshot::new("google-bert/bert-base-uncased");
    hub.cache_dir = Some(temp.path().into());
    let source = ModelSource::Hub(hub.clone());
    let snapshot = source.resolve(SnapshotAssets::Config)?;
    assert_eq!(AutoConfig::from_source(&source)?.model_type(), "bert");
    hub.offline = true;
    assert_eq!(
        ModelSource::Hub(hub)
            .resolve(SnapshotAssets::Config)?
            .commit,
        snapshot.commit
    );
    Ok(())
}

#[test]
fn tokenizer_registry_supports_custom_classes_without_modifying_auto_dispatch() -> Result<()> {
    use tokenizers::Tokenizer;
    let temp = tempfile::tempdir()?;
    let path = temp.path();
    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n";
    fs::write(path.join("custom_vocab.txt"), vocab)?;
    fs::write(path.join("config.json"), r#"{"model_type":"custom_text"}"#)?;
    assert!(AutoTokenizer::from_pretrained(path).is_err());

    fn load(directory: &Path, settings: &Value, specials: &Value) -> Result<Tokenizer> {
        crate::transformers::models::bert::tokenization_bert::from_vocab(
            directory.join("custom_vocab.txt"),
            settings,
            specials,
        )
    }
    let mut registry = TokenizerRegistry::default();
    let registration = TokenizerRegistration {
        class: "CustomTokenizer",
        assets: &["custom_vocab.txt"],
        default_pad_token: Some("[PAD]"),
        load,
    };
    assert!(
        registry
            .register_model_type("custom_text", registration.class)
            .is_err()
    );
    registry.register(registration)?;
    assert!(registry.register(registration).is_err());
    registry.register_model_type("custom_text", "CustomTokenizerFast")?;
    assert!(
        registry
            .register_model_type("custom_text", "BertTokenizer")
            .is_err()
    );

    let source = ModelSource::Local(path.to_owned());
    let tokenizer = AutoTokenizer::from_source_with_registry(&source, &registry)?;
    let expected = [2, 5, 3];
    assert_eq!(
        tokenizer
            .encode("HELLO", None, Default::default())?
            .get_ids(),
        expected
    );

    // An explicit class works with no model mapping. Saving serializes the
    // full pipeline so the default loader needs neither custom registration.
    fs::write(path.join("config.json"), r#"{"model_type":"unregistered"}"#)?;
    fs::write(
        path.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"CustomTokenizerFast"}"#,
    )?;
    let tokenizer = AutoTokenizer::from_pretrained_with_registry(path, &registry)?;
    assert_eq!(
        tokenizer
            .encode("HELLO", None, Default::default())?
            .get_ids(),
        expected
    );
    tokenizer.save_pretrained(path)?;
    assert_eq!(
        AutoTokenizer::from_pretrained(path)?
            .encode("HELLO", None, Default::default())?
            .get_ids(),
        expected
    );
    Ok(())
}

#[test]
fn model_family_registration_is_selective_and_atomic() -> Result<()> {
    use crate::transformers::models::{bert, gpt2};

    let mut registry = AutoRegistry::empty();
    registry.register(bert::REGISTRATION)?;
    assert!(
        registry
            .config_for_model("bert", Default::default())
            .is_ok()
    );
    assert!(
        registry
            .config_for_model("gpt2", Default::default())
            .is_err()
    );
    assert!(registry.register(bert::REGISTRATION).is_err());
    registry.register(gpt2::REGISTRATION)?;
    assert!(
        registry
            .config_for_model("gpt2", Default::default())
            .is_ok()
    );

    let invalid = ModelRegistration {
        model_type: TinyConfig::MODEL_TYPE,
        register: |registry| {
            registry.register_config::<TinyConfig>()?;
            anyhow::bail!("intentional registration error")
        },
    };
    assert!(registry.register(invalid).is_err());
    assert!(
        registry
            .config_for_model(
                TinyConfig::MODEL_TYPE,
                json!({"multiplier":2.0}).as_object().unwrap().clone()
            )
            .is_err()
    );
    let mut custom = AutoRegistry::default();
    custom.register(ModelRegistration {
        model_type: TinyConfig::MODEL_TYPE,
        register: |registry| {
            registry.register_config::<TinyConfig>()?;
            registry.register_model(TinyModel::new, None)
        },
    })?;
    let json = json!({"model_type": TinyConfig::MODEL_TYPE, "multiplier":2.0});
    assert!(custom.config_from_json(json.clone()).is_ok());
    assert!(AutoRegistry::default().config_from_json(json).is_err());
    Ok(())
}
