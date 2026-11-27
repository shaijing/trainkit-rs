use tch::nn;

use crate::torch::nn::modules::{AdaptiveAvgPool2d, Flatten, MaxPool2d, Relu};

fn basic_block(path: nn::Path<'_>, input: i64, output: i64, stride: i64) -> nn::FuncT<'static> {
    let conv1 = conv(&path / "conv1", input, output, 3, stride, 1);
    let bn1 = nn::batch_norm2d(&path / "bn1", output, Default::default());
    let conv2 = conv(&path / "conv2", output, output, 3, 1, 1);
    let bn2 = nn::batch_norm2d(&path / "bn2", output, Default::default());
    let shortcut = projection(&path, input, output, stride);

    nn::func_t(move |xs, train| {
        let residual = match &shortcut {
            Some(projection) => xs.apply_t(projection, train),
            None => xs.shallow_clone(),
        };
        let ys = xs
            .apply(&conv1)
            .apply_t(&bn1, train)
            .apply(&Relu)
            .apply(&conv2)
            .apply_t(&bn2, train);
        (ys + residual).apply(&Relu)
    })
}

const BOTTLENECK_EXPANSION: i64 = 4;

fn bottleneck(path: nn::Path<'_>, input: i64, planes: i64, stride: i64) -> nn::FuncT<'static> {
    let output = planes * BOTTLENECK_EXPANSION;
    let conv1 = conv(&path / "conv1", input, planes, 1, 1, 0);
    let bn1 = nn::batch_norm2d(&path / "bn1", planes, Default::default());
    let conv2 = conv(&path / "conv2", planes, planes, 3, stride, 1);
    let bn2 = nn::batch_norm2d(&path / "bn2", planes, Default::default());
    let conv3 = conv(&path / "conv3", planes, output, 1, 1, 0);
    let bn3 = nn::batch_norm2d(&path / "bn3", output, Default::default());
    let shortcut = projection(&path, input, output, stride);

    nn::func_t(move |xs, train| {
        let residual = match &shortcut {
            Some(shortcut) => xs.apply_t(shortcut, train),
            None => xs.shallow_clone(),
        };
        let ys = xs
            .apply(&conv1)
            .apply_t(&bn1, train)
            .apply(&Relu)
            .apply(&conv2)
            .apply_t(&bn2, train)
            .apply(&Relu)
            .apply(&conv3)
            .apply_t(&bn3, train);
        (ys + residual).apply(&Relu)
    })
}

fn conv(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    size: i64,
    stride: i64,
    padding: i64,
) -> nn::Conv2D {
    nn::conv2d(
        path,
        input,
        output,
        size,
        nn::ConvConfig {
            stride,
            padding,
            bias: false,
            ..Default::default()
        },
    )
}

fn projection(
    path: &nn::Path<'_>,
    input: i64,
    output: i64,
    stride: i64,
) -> Option<nn::SequentialT> {
    (stride != 1 || input != output).then(|| {
        nn::seq_t()
            .add(conv(path / "shortcut" / "0", input, output, 1, stride, 0))
            .add(nn::batch_norm2d(
                path / "shortcut" / "1",
                output,
                Default::default(),
            ))
    })
}

enum Stem {
    Cifar,
    ImageNet,
}

enum Block {
    Basic,
    Bottleneck,
}

fn build_resnet(
    path: &nn::Path<'_>,
    input_channels: i64,
    num_classes: i64,
    stem: Stem,
    block: Block,
    layers: [usize; 4],
) -> nn::SequentialT {
    let (size, stride, padding) = match stem {
        Stem::Cifar => (3, 1, 1),
        Stem::ImageNet => (7, 2, 3),
    };
    let mut model = nn::seq_t()
        .add(conv(
            path / "conv1",
            input_channels,
            64,
            size,
            stride,
            padding,
        ))
        .add(nn::batch_norm2d(path / "bn1", 64, Default::default()))
        .add(Relu);
    if let Stem::ImageNet = stem {
        let mut pool = MaxPool2d::new([3, 3]);
        pool.config.stride = Some([2, 2]);
        pool.config.padding = [1, 1];
        model = model.add(pool);
    }

    type BlockBuilder = fn(nn::Path<'_>, i64, i64, i64) -> nn::FuncT<'static>;
    let (make_block, expansion): (BlockBuilder, i64) = match block {
        Block::Basic => (basic_block, 1),
        Block::Bottleneck => (bottleneck, BOTTLENECK_EXPANSION),
    };
    let mut input = 64;
    for (stage, (planes, count)) in [64, 128, 256, 512].into_iter().zip(layers).enumerate() {
        let layer = path / format!("layer{}", stage + 1);
        for index in 0..count {
            let stride = if stage > 0 && index == 0 { 2 } else { 1 };
            model = model.add(make_block(&layer / index, input, planes, stride));
            input = planes * expansion;
        }
    }

    model
        .add(AdaptiveAvgPool2d::new([1, 1]))
        .add(Flatten::default())
        .add(nn::linear(
            path / "fc",
            input,
            num_classes,
            Default::default(),
        ))
}

macro_rules! resnet_variants {
    ($original:ident, $cifar:ident, $block:ident, $layers:expr) => {
        /// Builds the ImageNet variant with a 7×7 stem and max pooling.
        pub fn $original(
            path: &nn::Path<'_>,
            input_channels: i64,
            num_classes: i64,
        ) -> nn::SequentialT {
            build_resnet(
                path,
                input_channels,
                num_classes,
                Stem::ImageNet,
                Block::$block,
                $layers,
            )
        }

        /// Builds the CIFAR variant with a 3×3 stem at full resolution.
        pub fn $cifar(
            path: &nn::Path<'_>,
            input_channels: i64,
            num_classes: i64,
        ) -> nn::SequentialT {
            build_resnet(
                path,
                input_channels,
                num_classes,
                Stem::Cifar,
                Block::$block,
                $layers,
            )
        }
    };
}

resnet_variants!(resnet18, resnet18_c, Basic, [2, 2, 2, 2]);
resnet_variants!(resnet34, resnet34_c, Basic, [3, 4, 6, 3]);
resnet_variants!(resnet50, resnet50_c, Bottleneck, [3, 4, 6, 3]);
resnet_variants!(resnet101, resnet101_c, Bottleneck, [3, 4, 23, 3]);
resnet_variants!(resnet152, resnet152_c, Bottleneck, [3, 8, 36, 3]);
