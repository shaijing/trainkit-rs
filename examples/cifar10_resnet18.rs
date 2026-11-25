//! Train a CIFAR-10 ResNet-18 with Candle's SGD optimizer.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, Func, FuncT, ModuleT, Optimizer, SGD, VarBuilder, VarMap, loss,
};
use clap::Parser;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use tracing::info;

const SIDE: usize = 32;
const CHANNELS: usize = 3;
const CLASSES: usize = 10;
const RECORD_BYTES: usize = 1 + CHANNELS * SIDE * SIDE;

#[derive(Parser)]
#[command(about = "Train a ResNet-18 on CIFAR-10 binary batches with SGD")]
struct Args {
    #[arg(
        long,
        default_value = "/home/lingyu/.data/pytorch/cifar-10-batches-bin"
    )]
    data_dir: PathBuf,
    #[arg(long, default_value_t = 20)]
    epochs: usize,
    #[arg(long, default_value_t = 128)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.01)]
    lr: f64,
    /// Use the CUDA device at this index (requires the cuda feature).
    #[arg(long)]
    cuda: Option<usize>,
    /// Use BF16 for CUDA convolution and linear layers with FP32 SGD updates.
    #[arg(long)]
    bf16: bool,
    /// Run one training batch and one evaluation batch.
    #[arg(long)]
    smoke: bool,
    #[arg(long, default_value_t = 42)]
    shuffle_seed: u64,
}

struct Split {
    images: Tensor,
    labels: Tensor,
}

impl Split {
    fn load(dir: &Path, files: &[&str]) -> Result<Self> {
        let mut images = Vec::with_capacity(files.len() * 10_000 * (RECORD_BYTES - 1));
        let mut labels = Vec::with_capacity(files.len() * 10_000);
        for file in files {
            let path = dir.join(file);
            let data = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                data.len() == 10_000 * RECORD_BYTES,
                "{} must contain 10,000 CIFAR-10 binary records",
                path.display()
            );
            for record in data.as_chunks::<RECORD_BYTES>().0 {
                ensure!(
                    usize::from(record[0]) < CLASSES,
                    "invalid CIFAR-10 label in {}",
                    path.display()
                );
                labels.push(u32::from(record[0]));
                images.extend_from_slice(&record[1..]);
            }
        }

        let count = labels.len();
        Ok(Self {
            images: Tensor::from_vec(images, (count, CHANNELS, SIDE, SIDE), &Device::Cpu)?,
            labels: Tensor::from_vec(labels, count, &Device::Cpu)?,
        })
    }

    fn batch(&self, indices: &[u32], device: &Device) -> Result<(Tensor, Tensor)> {
        let indices = Tensor::new(indices, &Device::Cpu)?;
        let images = self.images.index_select(&indices, 0)?.to_device(device)?;
        let images = (images.to_dtype(DType::F32)? / 255.)?;
        let labels = self.labels.index_select(&indices, 0)?.to_device(device)?;
        Ok((images, labels))
    }
}

fn conv2d_for_dtype(conv: Conv2d, dtype: DType) -> Func<'static> {
    Func::new(move |xs| {
        if dtype == DType::F32 {
            return xs.apply(&conv);
        }
        // Cast inside the forward pass so backward reaches the FP32 parameter.
        let weight = conv.weight().to_dtype(dtype)?;
        xs.apply(&Conv2d::new(weight, None, *conv.config()))
    })
}

fn batch_norm_fp32(bn: candle_nn::BatchNorm) -> FuncT<'static> {
    FuncT::new(move |xs, train| {
        xs.to_dtype(DType::F32)?
            .apply_t(&bn, train)?
            .to_dtype(xs.dtype())
    })
}

fn basic_block(
    input: usize,
    output: usize,
    stride: usize,
    vb: VarBuilder<'_>,
    dtype: DType,
) -> candle_core::Result<FuncT<'static>> {
    let config = Conv2dConfig {
        stride,
        padding: 1,
        ..Default::default()
    };
    let conv1 = candle_nn::conv2d_no_bias(input, output, 3, config, vb.pp("conv1"))?;
    let conv1 = conv2d_for_dtype(conv1, dtype);
    let bn1 = batch_norm_fp32(candle_nn::batch_norm(output, 1e-5, vb.pp("bn1"))?);
    let conv2 = candle_nn::conv2d_no_bias(
        output,
        output,
        3,
        Conv2dConfig {
            stride: 1,
            ..config
        },
        vb.pp("conv2"),
    )?;
    let conv2 = conv2d_for_dtype(conv2, dtype);
    let bn2 = batch_norm_fp32(candle_nn::batch_norm(output, 1e-5, vb.pp("bn2"))?);

    let projection = if stride != 1 || input != output {
        let conv = candle_nn::conv2d_no_bias(
            input,
            output,
            1,
            Conv2dConfig {
                stride,
                ..Default::default()
            },
            vb.pp("downsample.0"),
        )?;
        let conv = conv2d_for_dtype(conv, dtype);
        let bn = batch_norm_fp32(candle_nn::batch_norm(output, 1e-5, vb.pp("downsample.1"))?);
        Some((conv, bn))
    } else {
        None
    };

    Ok(FuncT::new(move |xs, train| {
        let residual = match &projection {
            Some((conv, bn)) => xs.apply(conv)?.apply_t(bn, train)?,
            None => xs.clone(),
        };
        let ys = xs
            .apply(&conv1)?
            .apply_t(&bn1, train)?
            .relu()?
            .apply(&conv2)?
            .apply_t(&bn2, train)?;
        (ys + residual)?.relu()
    }))
}

fn resnet18(vb: VarBuilder<'_>, dtype: DType) -> candle_core::Result<impl ModuleT> {
    // Keep the 32×32 feature map through the first residual stage.
    let stem = candle_nn::conv2d_no_bias(
        CHANNELS,
        64,
        3,
        Conv2dConfig {
            padding: 1,
            ..Default::default()
        },
        vb.pp("conv1"),
    )?;
    let stem = conv2d_for_dtype(stem, dtype);
    let bn = batch_norm_fp32(candle_nn::batch_norm(64, 1e-5, vb.pp("bn1"))?);
    let mut blocks = Vec::with_capacity(8);
    let mut input = 64;
    for (stage, output) in [64, 128, 256, 512].into_iter().enumerate() {
        let layer = vb.pp(format!("layer{}", stage + 1));
        let stride = if stage == 0 { 1 } else { 2 };
        blocks.push(basic_block(input, output, stride, layer.pp(0), dtype)?);
        blocks.push(basic_block(output, output, 1, layer.pp(1), dtype)?);
        input = output;
    }
    let classifier = candle_nn::linear(input, CLASSES, vb.pp("fc"))?;

    Ok(FuncT::new(move |xs, train| {
        let mut xs = xs
            .to_dtype(dtype)?
            .apply(&stem)?
            .apply_t(&bn, train)?
            .relu()?;
        for block in &blocks {
            xs = xs.apply_t(block, train)?;
        }
        let pooled = xs.to_dtype(DType::F32)?.mean((2, 3))?.to_dtype(dtype)?;
        if dtype == DType::F32 {
            return pooled.apply(&classifier);
        }
        let weight = classifier.weight().to_dtype(dtype)?;
        let bias = classifier
            .bias()
            .map(|bias| bias.to_dtype(dtype))
            .transpose()?;
        pooled.apply(&candle_nn::Linear::new(weight, bias))
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    tracing_subscriber::fmt().with_target(false).init();
    ensure!(args.epochs > 0, "--epochs must be positive");
    ensure!(args.batch_size > 0, "--batch-size must be positive");
    ensure!(
        args.lr.is_finite() && args.lr > 0.,
        "--lr must be finite and positive"
    );
    ensure!(!args.bf16 || args.cuda.is_some(), "--bf16 requires --cuda");
    let device = match args.cuda {
        Some(index) => {
            ensure!(cfg!(feature = "cuda"), "--cuda requires --features cuda");
            Device::new_cuda(index).with_context(|| format!("opening CUDA device {index}"))?
        }
        None => Device::Cpu,
    };

    info!(data_dir = %args.data_dir.display(), "Loading CIFAR-10");
    let train = Split::load(
        &args.data_dir,
        &[
            "data_batch_1.bin",
            "data_batch_2.bin",
            "data_batch_3.bin",
            "data_batch_4.bin",
            "data_batch_5.bin",
        ],
    )?;
    let test = Split::load(&args.data_dir, &["test_batch.bin"])?;
    let mut train_indices: Vec<_> = (0..train.labels.dim(0)? as u32).collect();
    let test_indices: Vec<_> = (0..test.labels.dim(0)? as u32).collect();
    let mut rng = StdRng::seed_from_u64(args.shuffle_seed);

    let vars = VarMap::new();
    let dtype = if args.bf16 { DType::BF16 } else { DType::F32 };
    let model = resnet18(VarBuilder::from_varmap(&vars, DType::F32, &device), dtype)?;
    let mut optimizer = SGD::new(vars.all_vars(), args.lr)?;

    let (epochs, batch_limit) = if args.smoke {
        (1, 1)
    } else {
        (args.epochs, usize::MAX)
    };
    info!(
        device = ?device,
        compute_dtype = ?dtype,
        epochs,
        batch_size = args.batch_size,
        learning_rate = args.lr,
        shuffle_seed = args.shuffle_seed,
        smoke = args.smoke,
        train_samples = train_indices.len(),
        test_samples = test_indices.len(),
        "Starting training"
    );

    let train_batches = train_indices
        .len()
        .div_ceil(args.batch_size)
        .min(batch_limit);
    let training_start = Instant::now();
    for epoch in 1..=epochs {
        let epoch_start = Instant::now();
        info!(epoch, epochs, "Starting epoch");
        train_indices.shuffle(&mut rng);
        let mut loss_sum = 0.;
        let mut trained = 0;
        for (batch_index, indices) in train_indices
            .chunks(args.batch_size)
            .take(batch_limit)
            .enumerate()
        {
            let (images, labels) = train.batch(indices, &device)?;
            let logits = model.forward_t(&images, true)?.to_dtype(DType::F32)?;
            let batch_loss = loss::cross_entropy(&logits, &labels)?;
            let batch_loss_value = batch_loss.to_scalar::<f32>()?;
            ensure!(
                batch_loss_value.is_finite(),
                "non-finite training loss in epoch {epoch}"
            );
            optimizer.backward_step(&batch_loss)?;
            loss_sum += f64::from(batch_loss_value) * indices.len() as f64;
            trained += indices.len();
            let batch = batch_index + 1;
            if batch == 1 || batch % 10 == 0 || batch == train_batches {
                info!(
                    epoch,
                    batch,
                    train_batches,
                    batch_loss = batch_loss_value,
                    train_loss = loss_sum / trained as f64,
                    elapsed_secs = epoch_start.elapsed().as_secs_f64(),
                    "Training progress"
                );
            }
        }

        info!(
            epoch,
            train_loss = loss_sum / trained as f64,
            trained,
            "Starting evaluation"
        );
        let mut correct = 0;
        let mut evaluated = 0;
        for indices in test_indices.chunks(args.batch_size).take(batch_limit) {
            let (images, labels) = test.batch(indices, &device)?;
            let logits = model.forward_t(&images, false)?.to_dtype(DType::F32)?;
            correct += logits
                .argmax(D::Minus1)?
                .eq(&labels)?
                .to_dtype(DType::U32)?
                .sum_all()?
                .to_scalar::<u32>()? as usize;
            evaluated += indices.len();
        }

        info!(
            epoch,
            epochs,
            train_loss = loss_sum / trained as f64,
            test_accuracy_pct = 100. * correct as f64 / evaluated as f64,
            trained,
            correct,
            evaluated,
            elapsed_secs = epoch_start.elapsed().as_secs_f64(),
            "Finished epoch"
        );
    }
    info!(
        elapsed_secs = training_start.elapsed().as_secs_f64(),
        "Finished training"
    );
    Ok(())
}
