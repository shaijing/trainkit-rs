use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use trainkit::torch::models::resnet::resnet18_c;
use clap::Parser;
use tch::{Device, Tensor, nn, nn::ModuleT};

#[derive(Parser)]
#[command(about = "Verify Rust ResNet-18 against Python-exported safetensors")]
struct Args {
    /// Python ResNet-18 CIFAR weights.
    weights: PathBuf,
    /// Test inputs and logits produced by Python.
    expected: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    tch::set_num_threads(2);
    let mut vars = nn::VarStore::new(Device::Cpu);
    let model = resnet18_c(&vars.root(), 3, 10);
    vars.load(&args.weights)
        .with_context(|| format!("loading model weights from {}", args.weights.display()))?;

    let expected: HashMap<_, _> = Tensor::read_safetensors(&args.expected)?
        .into_iter()
        .collect();
    let inputs = expected.get("inputs").context("missing reference inputs")?;
    let logits = expected.get("logits").context("missing reference logits")?;
    let output = tch::no_grad(|| model.forward_t(inputs, false));
    ensure!(output.size() == logits.size(), "logit shapes differ");
    let max_error = (&output - logits).abs().max().double_value(&[]);
    ensure!(
        output.f_allclose(logits, 1e-5, 1e-6, false)?,
        "logits differ from Python (max absolute error {max_error:e})"
    );
    println!("Python safetensors loaded successfully (max logit error {max_error:e}).");
    Ok(())
}
