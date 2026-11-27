//! Train CIFAR-10 ResNet-18 with Rust SGD and Rivet Arrow IPC File data loading.
//!
//! Prepare the default dataset and run one training and evaluation batch:
//!
//! ```sh
//! rivet download torch:CIFAR10 --format arrow
//! just run-tch --locked --example cifar10_resnet18_tch -- --smoke
//! ```

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rivet_data::dataset::DatasetLoadResult;
use rivet_vision::api::{DatasetLocation, LoadDatasetOptions, load_dataset};
use rivet_vision::pipeline::ImagePipeline;
use rivet_vision::sample::image::ImageBatch;
use tch::nn::{self, ModuleT};
use tch::{Device, Kind, Tensor};
use tracing::info;
use tracing_subscriber::fmt::time::ChronoLocal;
use trainkit::torch::amp::autocast;
use trainkit::torch::models::resnet::resnet18_c;
use trainkit::torch::optim::lr_scheduler::{LrScheduler, Schedule};
use trainkit::torch::optim::sgd::{Sgd, SgdConfig};

const SIDE: usize = 32;
const CHANNELS: usize = 3;
const CLASSES: i64 = 10;
const MEAN: [f32; CHANNELS] = [0.4914, 0.4822, 0.4465];
const STD: [f32; CHANNELS] = [0.2470, 0.2435, 0.2616];

#[derive(Parser)]
#[command(about = "Train a ResNet-18 on CIFAR-10 with Rivet Arrow IPC File, tch, and SGD")]
struct Args {
    /// Rivet dataset source or local Arrow IPC dataset directory (default: torch:CIFAR10).
    /// For torch: sources, prepare the cache with rivet download <source> --format arrow.
    #[arg(long, conflicts_with = "data_dir")]
    dataset: Option<String>,
    /// Local dataset directory containing train.arrow and test.arrow.
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Number of Rivet data loading workers.
    #[arg(long, default_value_t = 4)]
    workers: usize,
    #[arg(long, default_value_t = 200)]
    epochs: usize,
    #[arg(long, visible_alias = "batch_size", default_value_t = 128)]
    batch_size: usize,
    /// Initial learning rate for cosine annealing.
    #[arg(long, default_value_t = 0.1)]
    lr: f64,
    /// SGD momentum.
    #[arg(long, default_value_t = 0.9)]
    momentum: f64,
    /// SGD weight decay.
    #[arg(long, visible_alias = "weight_decay", default_value_t = 5e-4)]
    weight_decay: f64,
    /// Lower bound for the cosine learning rate.
    #[arg(
        long,
        visible_alias = "lr_min",
        alias = "min-lr",
        default_value_t = 1e-6
    )]
    lr_min: f64,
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

    let images = Tensor::f_from_slice(&batch.images.to_vec::<f32>()?)?
        .view([count as i64, CHANNELS as i64, SIDE as i64, SIDE as i64])
        .to_device(device);
    let labels = Tensor::f_from_slice(&labels)?.to_device(device);
    Ok((images, labels, count))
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
    ensure!(
        args.lr_min.is_finite() && (0.0..=args.lr).contains(&args.lr_min),
        "--lr-min must be finite and between 0 and --lr"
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
                "opening {source}; prepare its Arrow IPC File cache with rivet download '{source}' --format arrow"
            );
        }
        format!("opening {location:?}")
    })?;
    let DatasetLoadResult::Bundle(bundle) = loaded else {
        anyhow::bail!(
            "CIFAR-10 requires both train and test splits; pass the dataset directory instead of a single split file"
        );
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
            .workers(args.workers)
            .prefetch_batches(2)
    };
    let train = pipeline(train)
        .random_crop(SIDE as u32, SIDE as u32, 4)
        .random_horizontal_flip(0.5)
        .to_tensor()
        .normalize(MEAN.to_vec(), STD.to_vec())
        .seed(args.shuffle_seed)
        .shuffle(args.shuffle_seed);
    let test = pipeline(test)
        .to_tensor()
        .normalize(MEAN.to_vec(), STD.to_vec());

    tch::manual_seed(args.shuffle_seed as i64);
    let vars = nn::VarStore::new(device);
    let model = resnet18_c(&vars.root(), CHANNELS as i64, CLASSES);
    let mut optimizer = Sgd::build(
        &vars,
        SgdConfig {
            lr: args.lr,
            momentum: args.momentum,
            weight_decay: args.weight_decay,
            ..Default::default()
        },
    )?;

    let epochs = if args.smoke { 1 } else { args.epochs };
    let mut scheduler = LrScheduler::new(
        Schedule::CosineAnnealing {
            steps: epochs as u64,
            min_lr: args.lr_min,
        },
        [args.lr],
    )?;
    info!(
        device = ?device,
        bf16 = args.bf16,
        epochs,
        batch_size = args.batch_size,
        learning_rate = args.lr,
        momentum = args.momentum,
        weight_decay = args.weight_decay,
        lr_min = args.lr_min,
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
        let learning_rate = scheduler.set_step((epoch - 1) as u64)[0];
        scheduler.apply(&mut optimizer)?;
        info!(epoch, epochs, learning_rate, "Starting epoch");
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
            let logits = autocast::autocast(device, Kind::BFloat16, args.bf16, || {
                model.forward_t(&images, true)
            })?;
            let batch_loss = logits
                .to_kind(Kind::Float)
                .cross_entropy_for_logits(&labels);
            let batch_loss_value = batch_loss.double_value(&[]);
            ensure!(
                batch_loss_value.is_finite(),
                "non-finite training loss in epoch {epoch}"
            );
            optimizer.backward_step(&batch_loss)?;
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
            let logits = autocast::autocast(device, Kind::BFloat16, args.bf16, || {
                model.forward_t(&images, false)
            })?;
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
