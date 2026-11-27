use std::{collections::BTreeMap, fs};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tch::{Kind, Tensor, no_grad_guard};

use super::*;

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
