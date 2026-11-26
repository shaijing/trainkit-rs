//! Train CIFAR-10 ResNet-18 with tch SGD and Rivet Lance data loading.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use can::autocast;
use clap::Parser;
use rivet_data::dataset::DatasetLoadResult;
use rivet_vision::api::{DatasetLocation, LoadDatasetOptions, load_dataset};
use rivet_vision::pipeline::ImagePipeline;
use rivet_vision::sample::image::ImageBatch;
use tch::nn::{self, ModuleT, OptimizerConfig};
use tch::{Device, Kind, Tensor};
use tracing::info;
use tracing_subscriber::fmt::time::ChronoLocal;

const SIDE: usize = 32;
const CHANNELS: usize = 3;
const CLASSES: i64 = 10;

#[derive(Parser)]
#[command(about = "Train a ResNet-18 on a Rivet CIFAR-10 Lance dataset with tch and SGD")]
struct Args {
    /// Rivet dataset source or local Lance root (default: torch:CIFAR10).
    /// For torch: sources, prepare the Lance cache with rivet download <source> --format lance.
    #[arg(long, conflicts_with = "data_dir")]
    dataset: Option<String>,
    /// Local Lance root containing the train and test splits.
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
    /// Use the CUDA device at this index.
    #[arg(long)]
    cuda: Option<usize>,
    /// Enable CUDA BF16 autocast with FP32 gradients and SGD updates.
    #[arg(long, requires = "cuda")]
    bf16: bool,
    /// Run one training batch and one evaluation batch.
    #[arg(long)]
    smoke: bool,
    #[arg(long, default_value_t = 42)]
    shuffle_seed: u64,
}

fn tch_batch(batch: ImageBatch, device: Device) -> Result<(Tensor, Tensor, usize)> {
    let labels = batch.labels.to_vec::<i64>()?;
    let count = labels.len();
    ensure!(
        batch.images.dims() == [count, CHANNELS, SIDE, SIDE],
        "expected CIFAR-10 images shaped [{count}, {CHANNELS}, {SIDE}, {SIDE}], got {:?}",
        batch.images.dims()
    );
    ensure!(
        labels.iter().all(|label| (0..CLASSES).contains(label)),
        "CIFAR-10 labels must be in 0..{CLASSES}"
    );

    let images = Tensor::f_from_slice(&batch.images.to_vec::<u8>()?)?
        .view([count as i64, CHANNELS as i64, SIDE as i64, SIDE as i64])
        .to_device(device)
        .to_kind(Kind::Float)
        / 255.;
    let labels = Tensor::f_from_slice(&labels)?.to_device(device);
    Ok((images, labels, count))
}

fn basic_block(path: nn::Path<'_>, input: i64, output: i64, stride: i64) -> nn::FuncT<'static> {
    let conv1 = nn::conv2d(
        &path / "conv1",
        input,
        output,
        3,
        nn::ConvConfig {
            stride,
            padding: 1,
            bias: false,
            ..Default::default()
        },
    );
    let bn1 = nn::batch_norm2d(&path / "bn1", output, Default::default());
    let conv2 = nn::conv2d(
        &path / "conv2",
        output,
        output,
        3,
        nn::ConvConfig {
            padding: 1,
            bias: false,
            ..Default::default()
        },
    );
    let bn2 = nn::batch_norm2d(&path / "bn2", output, Default::default());
    let projection = (stride != 1 || input != output).then(|| {
        nn::seq_t()
            .add(nn::conv2d(
                &path / "downsample" / "0",
                input,
                output,
                1,
                nn::ConvConfig {
                    stride,
                    bias: false,
                    ..Default::default()
                },
            ))
            .add(nn::batch_norm2d(
                &path / "downsample" / "1",
                output,
                Default::default(),
            ))
    });

    nn::func_t(move |xs, train| {
        let residual = match &projection {
            Some(projection) => xs.apply_t(projection, train),
            None => xs.shallow_clone(),
        };
        let ys = xs
            .apply(&conv1)
            .apply_t(&bn1, train)
            .relu()
            .apply(&conv2)
            .apply_t(&bn2, train);
        (ys + residual).relu()
    })
}

fn resnet18(path: &nn::Path<'_>) -> nn::SequentialT {
    // Keep the CIFAR-10 resolution in the stem by omitting max pooling.
    let mut model = nn::seq_t()
        .add(nn::conv2d(
            path / "conv1",
            CHANNELS as i64,
            64,
            3,
            nn::ConvConfig {
                padding: 1,
                bias: false,
                ..Default::default()
            },
        ))
        .add(nn::batch_norm2d(path / "bn1", 64, Default::default()))
        .add_fn(Tensor::relu);

    let mut input = 64;
    for (stage, output) in [64, 128, 256, 512].into_iter().enumerate() {
        let layer = path / format!("layer{}", stage + 1);
        let stride = if stage == 0 { 1 } else { 2 };
        model = model
            .add(basic_block(&layer / "0", input, output, stride))
            .add(basic_block(&layer / "1", output, output, 1));
        input = output;
    }

    model
        .add_fn(|xs| xs.adaptive_avg_pool2d([1, 1]).flat_view())
        .add(nn::linear(path / "fc", input, CLASSES, Default::default()))
}

fn main() -> Result<()> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_timer(ChronoLocal::new("[%Y-%m-%d %H:%M:%S%.3f %:z]".into()))
        .with_target(false)
        .init();
    ensure!(args.epochs > 0, "--epochs must be positive");
    ensure!(args.batch_size > 0, "--batch-size must be positive");
    ensure!(args.workers > 0, "--workers must be positive");
    ensure!(
        args.lr.is_finite() && args.lr > 0.,
        "--lr must be finite and positive"
    );
    let device = match args.cuda {
        Some(index) => {
            ensure!(
                index < tch::Cuda::device_count() as usize,
                "CUDA device {index} is unavailable"
            );
            Device::Cuda(index)
        }
        None => Device::Cpu,
    };

    let location = match &args.data_dir {
        Some(path) => DatasetLocation::Local(path),
        None => DatasetLocation::from(args.dataset.as_deref().unwrap_or("torch:CIFAR10")),
    };
    info!(?location, "Opening Rivet CIFAR-10 dataset");
    let loaded = load_dataset(location, &LoadDatasetOptions::default()).with_context(|| {
        if let DatasetLocation::Remote(source) = location
            && source.starts_with("torch:")
        {
            return format!(
                "opening {source}; prepare its Lance cache with rivet download '{source}' --format lance"
            );
        }
        format!("opening {location:?}")
    })?;
    let DatasetLoadResult::Bundle(bundle) = loaded else {
        anyhow::bail!("CIFAR-10 requires a dataset with train and test splits");
    };
    let train = bundle
        .split("train")
        .context("missing CIFAR-10 train split")?;
    let test = bundle
        .split("test")
        .context("missing CIFAR-10 test split")?;
    ensure!(!train.is_empty(), "empty CIFAR-10 train split");
    ensure!(!test.is_empty(), "empty CIFAR-10 test split");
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

    tch::manual_seed(args.shuffle_seed as i64);
    let vars = nn::VarStore::new(device);
    let model = resnet18(&vars.root());
    let mut optimizer = nn::Sgd::default().build(&vars, args.lr)?;

    let epochs = if args.smoke { 1 } else { args.epochs };
    info!(
        device = ?device,
        bf16 = args.bf16,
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
            let (images, labels, count) = tch_batch(batch, device)?;
            let logits = autocast::cuda_bf16(args.bf16, || model.forward_t(&images, true));
            let batch_loss = logits
                .to_kind(Kind::Float)
                .cross_entropy_for_logits(&labels);
            let batch_loss_value = batch_loss.double_value(&[]);
            ensure!(
                batch_loss_value.is_finite(),
                "non-finite training loss in epoch {epoch}"
            );
            optimizer.backward_step(&batch_loss);
            loss_sum += batch_loss_value * count as f64;
            trained += count;
        }
        ensure!(
            trained > 0,
            "Rivet yielded no training samples in epoch {epoch}"
        );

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
        let _no_grad = tch::no_grad_guard();
        for batch in test_loader.iter() {
            let batch =
                batch.map_err(|err| anyhow::anyhow!("loading Rivet evaluation batch: {err}"))?;
            let (images, labels, count) = tch_batch(batch, device)?;
            let logits = autocast::cuda_bf16(args.bf16, || model.forward_t(&images, false));
            correct += logits
                .argmax(-1, false)
                .eq_tensor(&labels)
                .sum(Kind::Int64)
                .int64_value(&[]) as usize;
            evaluated += count;
        }
        ensure!(
            evaluated > 0,
            "Rivet yielded no evaluation samples in epoch {epoch}"
        );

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
