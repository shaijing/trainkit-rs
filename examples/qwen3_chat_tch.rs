//! Single-turn chat with the official dense Qwen3-0.6B checkpoint.
//!
//! `just run-oxide qwen3_chat_tch`
//! `just run-oxide qwen3_chat_tch -- "Who are you?" --no-thinking --greedy`

use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use tch::{Cuda, Device};
use trainkit::transformers::{
    AutoLoadOptions, AutoModelForCausalLm, AutoTokenizer, HubSnapshot, ModelSource, SnapshotAssets,
    generation::GenerationOptions, models::auto::TokenizerOptions,
};

const MODEL_ID: &str = "Qwen/Qwen3-0.6B";

#[derive(Parser)]
#[command(about = "Run a single-turn Qwen3-0.6B chat")]
struct Args {
    #[arg(default_value = "Who are you?")]
    prompt: String,
    /// Use an existing local snapshot instead of resolving the Hub model.
    #[arg(long, conflicts_with = "offline")]
    snapshot: Option<PathBuf>,
    /// Resolve the Hub model from cache without network access.
    #[arg(long)]
    offline: bool,
    #[arg(long, default_value_t = 256)]
    max_new_tokens: usize,
    /// Use greedy decoding instead of temperature and top-k sampling.
    #[arg(long)]
    greedy: bool,
    /// Render the Qwen3 template with enable_thinking=false.
    #[arg(long)]
    no_thinking: bool,
    /// Use the CPU even when CUDA is available.
    #[arg(long)]
    cpu: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.prompt.trim().is_empty(),
        "the user prompt must not be empty"
    );
    let device = if !args.cpu && Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };
    let source = if let Some(directory) = args.snapshot {
        ModelSource::Local(directory)
    } else {
        let mut hub = HubSnapshot::new(MODEL_ID);
        hub.offline = args.offline;
        ModelSource::Hub(hub)
    };
    let snapshot = source.resolve(SnapshotAssets::All)?;
    let tokenizer = AutoTokenizer::from_pretrained(&snapshot.directory)?;
    let mut load = AutoLoadOptions::new(device);
    load.auto_dtype = device.is_cuda();
    let (_vars, model) =
        AutoModelForCausalLm::from_pretrained_with_options(&snapshot.directory, load)?;

    // Equivalent to the official template for one user message, no tools,
    // and add_generation_prompt=true.
    let mut prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        args.prompt
    );
    if args.no_thinking {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    let input = tokenizer.encode_tensors(
        &[(&prompt, None)],
        TokenizerOptions {
            add_special_tokens: false,
            ..Default::default()
        },
        device,
    )?;
    let eos = tokenizer
        .token_to_id("<|im_end|>")
        .context("Qwen3 tokenizer has no <|im_end|> token")?;
    let pad = tokenizer.token_to_id("<|endoftext|>").map(i64::from);
    let generated = model.generate(
        &input.input_ids,
        Some(&input.attention_mask),
        GenerationOptions {
            max_new_tokens: args.max_new_tokens,
            eos_token_id: Some(i64::from(eos)),
            pad_token_id: pad,
            temperature: (!args.greedy).then_some(0.6),
            top_k: (!args.greedy).then_some(20),
        },
    )?;
    let prompt_length = input.input_ids.size2()?.1;
    let output_length = generated.size2()?.1 - prompt_length;
    let reply = generated
        .f_get(0)?
        .f_narrow(0, prompt_length, output_length)?;
    let tokens = Vec::<i64>::try_from(reply.f_to_device(Device::Cpu)?)?
        .into_iter()
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    println!("{}", tokenizer.decode(&tokens, true)?);
    Ok(())
}
