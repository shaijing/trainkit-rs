use tch::{Tensor, nn};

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

/// Builds ResNet-18 with a small-image stem for CIFAR-style inputs.
pub fn resnet18(path: &nn::Path<'_>, input_channels: i64, num_classes: i64) -> nn::SequentialT {
    // Keep the CIFAR-10 resolution in the stem by omitting max pooling.
    let mut model = nn::seq_t()
        .add(nn::conv2d(
            path / "conv1",
            input_channels,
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
        .add(nn::linear(
            path / "fc",
            input,
            num_classes,
            Default::default(),
        ))
}
