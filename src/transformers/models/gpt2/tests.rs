use super::*;

#[test]
fn loads_both_hf_checkpoint_names_and_preserves_tied_gradient() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let config = Gpt2Config {
        n_positions: 8,
        vocab_size: 13,
        n_embd: 8,
        n_head: 2,
        n_layer: 1,
        attn_pdrop: 0.0,
        resid_pdrop: 0.0,
        embd_pdrop: 0.0,
        ..Default::default()
    };
    std::fs::write(path.join("config.json"), serde_json::to_vec(&config)?)?;
    let vars = nn::VarStore::new(Device::Cpu);
    let model = Gpt2LmHeadModel::new(&vars.root(), config)?;
    let ids = Tensor::from_slice(&[1_i64, 3, 2]).view([1, 3]);
    let expected = tch::no_grad(|| model.forward_t(&ids, false))?;

    for unprefixed in [false, true] {
        let tensors: Vec<_> = vars
            .variables()
            .into_iter()
            .map(|(name, value)| {
                if unprefixed {
                    (name.strip_prefix("transformer.").unwrap().to_owned(), value)
                } else {
                    (name, value)
                }
            })
            .collect();
        Tensor::write_safetensors(&tensors, path.join("model.safetensors"))?;
        let (loaded_vars, loaded) = Gpt2LmHeadModel::from_pretrained(path, Device::Cpu)?;
        let output = loaded.forward_with_options(
            &ids,
            Gpt2ForwardOptions {
                labels: Some(&ids),
                ..Default::default()
            },
            true,
        )?;
        assert!(output.logits.allclose(&expected, 1e-6, 1e-6, false));
        output.loss.unwrap().backward();
        let params = loaded_vars.variables();
        assert!(!params.contains_key("lm_head.weight"));
        let grad = params["transformer.wte.weight"].grad();
        assert!(grad.defined() && grad.abs().sum(Kind::Float).double_value(&[]) > 0.0);
    }
    Ok(())
}
