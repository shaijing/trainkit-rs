//! Train a CIFAR-10 ResNet-18 with Candle's SGD optimizer.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    Conv2d, Conv2dConfig, Func, FuncT, ModuleT, Optimizer, SGD, VarBuilder, VarMap, loss,
};
use clap::Parser;
use rivet_vision::datasets::LanceImageDataset;
use rivet_vision::pipeline::ImagePipeline;
use rivet_vision::sample::image::ImageBatch;
use rivet_vision::source::ImageSource;
use tracing::info;

const SIDE: usize = 32;
const CHANNELS: usize = 3;
const CLASSES: usize = 10;

#[derive(Parser)]
#[command(about = "Train a ResNet-18 on a Rivet CIFAR-10 Lance dataset with SGD")]
struct Args {
    /// Directory containing train.lance and test.lance.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Number of Rivet data loading workers.
    #[arg(long, default_value_t = 4)]
    workers: usize,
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

fn cached_data_dir() -> Result<PathBuf> {
    let root = PathBuf::from(std::env::var_os("HOME").context("set HOME or pass --data-dir")?)
        .join(".cache/rivet/datasets/derived/lance/cifar10");
    let mut candidates = Vec::new();
    for entry in root.read_dir().with_context(|| {
        format!(
            "reading {}; pass --data-dir to select a CIFAR-10 Lance dataset",
            root.display()
        )
    })? {
        let path = entry?.path();
        if path.join("train.lance").is_dir() && path.join("test.lance").is_dir() {
            candidates.push(path);
        }
    }
    ensure!(
        candidates.len() == 1,
        "expected one CIFAR-10 Lance dataset in {}; pass --data-dir",
        root.display()
    );
    Ok(candidates.remove(0))
}

fn open_split(root: &Path, split: &str) -> Result<ImageSource> {
    let path = root.join(format!("{split}.lance"));
    let dataset = LanceImageDataset::open(&path, "image", "label")
        .map_err(|err| anyhow::anyhow!("opening {}: {err}", path.display()))?;
    let source = ImageSource::from_encoded(Arc::new(dataset));
    ensure!(
        !source.is_empty(),
        "empty dataset split: {}",
        path.display()
    );
    Ok(source)
}

fn candle_batch(batch: ImageBatch, device: &Device) -> Result<(Tensor, Tensor, usize)> {
    let labels = batch.labels.to_vec::<i64>()?;
    let count = labels.len();
    ensure!(
        batch.images.dims() == [count, CHANNELS, SIDE, SIDE],
        "expected CIFAR-10 images shaped [{count}, {CHANNELS}, {SIDE}, {SIDE}], got {:?}",
        batch.images.dims()
    );
    let labels = labels
        .into_iter()
        .map(|label| {
            ensure!(
                (0..CLASSES as i64).contains(&label),
                "invalid CIFAR-10 label: {label}"
            );
            Ok(label as u32)
        })
        .collect::<Result<Vec<_>>>()?;
    let images = Tensor::from_vec(
        batch.images.to_vec::<u8>()?,
        (count, CHANNELS, SIDE, SIDE),
        device,
    )?;
    let images = (images.to_dtype(DType::F32)? / 255.)?;
    Ok((images, Tensor::from_vec(labels, count, device)?, count))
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
    ensure!(args.workers > 0, "--workers must be positive");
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

    let data_dir = match &args.data_dir {
        Some(path) => path.clone(),
        None => cached_data_dir()?,
    };
    info!(data_dir = %data_dir.display(), "Opening Rivet CIFAR-10 Lance dataset");
    let train = open_split(&data_dir, "train")?;
    let test = open_split(&data_dir, "test")?;
    let train_samples = train.len();
    let test_samples = test.len();
    let pipeline = |source| {
        ImagePipeline::from_source(source)
            .decode_image()
            .pil_to_tensor()
            .workers(args.workers)
            .prefetch_batches(2)
    };
    let train = pipeline(train).shuffle(args.shuffle_seed);
    let test = pipeline(test);

    let vars = VarMap::new();
    let dtype = if args.bf16 { DType::BF16 } else { DType::F32 };
    let model = resnet18(VarBuilder::from_varmap(&vars, DType::F32, &device), dtype)?;
    let mut optimizer = SGD::new(vars.all_vars(), args.lr)?;

    let epochs = if args.smoke { 1 } else { args.epochs };
    info!(
        device = ?device,
        compute_dtype = ?dtype,
        epochs,
        batch_size = args.batch_size,
        learning_rate = args.lr,
        shuffle_seed = args.shuffle_seed,
        smoke = args.smoke,
        workers = args.workers,
        train_samples,
        test_samples,
        "Starting training"
    );

    let training_start = Instant::now();
    for epoch in 1..=epochs {
        let epoch_start = Instant::now();
        info!(epoch, epochs, "Starting epoch");
        let mut train_loader = train.clone().epoch((epoch - 1) as u64);
        if args.smoke {
            train_loader = train_loader.take(args.batch_size);
        }
        let mut train_loader = train_loader
            .batch(args.batch_size, false)
            .compile()
            .map_err(|err| anyhow::anyhow!("building Rivet training loader: {err}"))?;
        let mut loss_sum = 0.;
        let mut trained = 0;
        for batch in train_loader.iter() {
            let batch =
                batch.map_err(|err| anyhow::anyhow!("loading Rivet training batch: {err}"))?;
            let (images, labels, count) = candle_batch(batch, &device)?;
            let logits = model.forward_t(&images, true)?.to_dtype(DType::F32)?;
            let batch_loss = loss::cross_entropy(&logits, &labels)?;
            let batch_loss_value = batch_loss.to_scalar::<f32>()?;
            ensure!(
                batch_loss_value.is_finite(),
                "non-finite training loss in epoch {epoch}"
            );
            optimizer.backward_step(&batch_loss)?;
            loss_sum += f64::from(batch_loss_value) * count as f64;
            trained += count;
        }

        info!(
            epoch,
            train_loss = loss_sum / trained as f64,
            trained,
            "Starting evaluation"
        );
        let mut correct = 0;
        let mut evaluated = 0;
        let mut test_loader = test.clone();
        if args.smoke {
            test_loader = test_loader.take(args.batch_size);
        }
        let mut test_loader = test_loader
            .batch(args.batch_size, false)
            .compile()
            .map_err(|err| anyhow::anyhow!("building Rivet evaluation loader: {err}"))?;
        for batch in test_loader.iter() {
            let batch =
                batch.map_err(|err| anyhow::anyhow!("loading Rivet evaluation batch: {err}"))?;
            let (images, labels, count) = candle_batch(batch, &device)?;
            let logits = model.forward_t(&images, false)?.to_dtype(DType::F32)?;
            correct += logits
                .argmax(D::Minus1)?
                .eq(&labels)?
                .to_dtype(DType::U32)?
                .sum_all()?
                .to_scalar::<u32>()? as usize;
            evaluated += count;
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
