use tch::{Kind, Tensor, nn, nn::ModuleT, no_grad};

use crate::torch::kernels::flash_attention::{flash_attn, flash_attn_qkv_packed};

#[derive(Debug, Clone, Copy)]
pub struct VitConfig {
    pub img_size: i64,
    pub patch_size: i64,
    pub in_ch: i64,
    pub embed_dim: i64,
    pub num_heads: i64,
    pub num_layers: usize,
    pub mlp_dim: i64,
    pub num_classes: i64,
    pub dropout: f64,
}

impl Default for VitConfig {
    fn default() -> Self {
        Self {
            img_size: 32,
            patch_size: 4,
            in_ch: 3,
            embed_dim: 256,
            num_heads: 8,
            num_layers: 6,
            mlp_dim: 1024,
            num_classes: 10,
            dropout: 0.1,
        }
    }
}

fn xavier(fan_in: i64, fan_out: i64) -> nn::Init {
    let bound = (6.0 / (fan_in + fan_out) as f64).sqrt();
    nn::Init::Uniform {
        lo: -bound,
        up: bound,
    }
}

fn linear(path: nn::Path<'_>, input: i64, output: i64, bias: nn::Init) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: xavier(input, output),
            bs_init: Some(bias),
            bias: true,
        },
    )
}

fn layer_norm(path: nn::Path<'_>, dim: i64, eps: f64) -> nn::LayerNorm {
    nn::layer_norm(
        path,
        vec![dim],
        nn::LayerNormConfig {
            eps,
            ..Default::default()
        },
    )
}

// PyTorch's trunc_normal_ defaults to absolute bounds of [-2, 2].
fn trunc_normal(tensor: &mut Tensor, std: f64) {
    no_grad(|| {
        let _ = tensor.normal_(0.0, std);
        loop {
            let outside = tensor.lt(-2.0).logical_or(&tensor.gt(2.0));
            if outside.any().int64_value(&[]) == 0 {
                break;
            }
            let samples = tensor.empty_like().normal_(0.0, std);
            tensor.copy_(&samples.where_self(&outside, tensor));
        }
    });
}

#[derive(Debug)]
enum Attention {
    Separate {
        q: nn::Linear,
        k: nn::Linear,
        v: nn::Linear,
        out: nn::Linear,
    },
    Packed {
        weight: Tensor,
        bias: Tensor,
        out: nn::Linear,
    },
}

impl Attention {
    fn forward(
        &self,
        input: &Tensor,
        heads: i64,
        dropout: f64,
        train: bool,
        oxide: bool,
    ) -> Tensor {
        let (batch, tokens, dim) = input.size3().unwrap();
        let head_dim = dim / heads;
        let flash_supported = |projection: &Tensor| {
            oxide
                && projection.device().is_cuda()
                && matches!(projection.kind(), Kind::Half | Kind::BFloat16)
                && (8..=256).contains(&head_dim)
                && head_dim % 8 == 0
        };
        let split_heads = |x: Tensor| x.unflatten(-1, [heads, head_dim]);
        let merge_heads = |x: Tensor| x.transpose(1, 2).contiguous().view([batch, tokens, dim]);
        match self {
            Self::Separate { q, k, v, out } => {
                let q = split_heads(input.apply(q));
                let k = split_heads(input.apply(k));
                let v = split_heads(input.apply(v));
                let attended = if flash_supported(&q) && (!train || dropout == 0.0) {
                    let (output, _) =
                        flash_attn(&q, &k, &v, Default::default(), Default::default())
                            .expect("ViT CUDA Oxide attention failed");
                    output.view([batch, tokens, dim])
                } else {
                    let q = q.transpose(1, 2);
                    let k = k.transpose(1, 2);
                    let v = v.transpose(1, 2);
                    let scores = q.matmul(&k.transpose(-2, -1)) / (head_dim as f64).sqrt();
                    let weights = scores.softmax(-1, None).dropout(dropout, train);
                    merge_heads(weights.matmul(&v))
                };
                attended.apply(out)
            }
            Self::Packed { weight, bias, out } => {
                let projection = input.linear(weight, Some(bias));
                let attended = if flash_supported(&projection) {
                    let qkv = projection.unflatten(-1, [3, heads, head_dim]);
                    let (output, _) =
                        flash_attn_qkv_packed(&qkv, Default::default(), Default::default())
                            .expect("ViT CUDA Oxide packed attention failed");
                    output.view([batch, tokens, dim])
                } else {
                    let qkv = projection.chunk(3, -1);
                    let attended = Tensor::scaled_dot_product_attention(
                        &split_heads(qkv[0].shallow_clone()).transpose(1, 2),
                        &split_heads(qkv[1].shallow_clone()).transpose(1, 2),
                        &split_heads(qkv[2].shallow_clone()).transpose(1, 2),
                        None::<&Tensor>,
                        0.0,
                        false,
                        None,
                        false,
                    );
                    merge_heads(attended)
                };
                attended.apply(out)
            }
        }
        .dropout(dropout, train)
    }
}

#[derive(Debug)]
struct EncoderLayer {
    ln1: nn::LayerNorm,
    attention: Attention,
    ln2: nn::LayerNorm,
    fc1: nn::Linear,
    fc2: nn::Linear,
}

impl EncoderLayer {
    fn new(path: nn::Path<'_>, config: VitConfig, imagenet: bool) -> Self {
        let dim = config.embed_dim;
        let zero = nn::Init::Const(0.0);
        if imagenet {
            let attn = &path / "self_attention";
            let bound = 1.0 / (dim as f64).sqrt();
            let mlp_bias = nn::Init::Randn {
                mean: 0.0,
                stdev: 1e-6,
            };
            Self {
                ln1: layer_norm(&path / "ln_1", dim, 1e-6),
                attention: Attention::Packed {
                    weight: attn.var("in_proj_weight", &[3 * dim, dim], xavier(dim, 3 * dim)),
                    bias: attn.zeros("in_proj_bias", &[3 * dim]),
                    out: nn::linear(
                        &attn / "out_proj",
                        dim,
                        dim,
                        nn::LinearConfig {
                            ws_init: nn::Init::Uniform {
                                lo: -bound,
                                up: bound,
                            },
                            bs_init: Some(zero),
                            bias: true,
                        },
                    ),
                },
                ln2: layer_norm(&path / "ln_2", dim, 1e-6),
                fc1: linear(&path / "mlp" / "0", dim, config.mlp_dim, mlp_bias),
                fc2: linear(&path / "mlp" / "3", config.mlp_dim, dim, mlp_bias),
            }
        } else {
            let attn = &path / "mhsa";
            Self {
                ln1: layer_norm(&path / "ln1", dim, 1e-5),
                attention: Attention::Separate {
                    q: linear(&attn / "q_proj", dim, dim, zero),
                    k: linear(&attn / "k_proj", dim, dim, zero),
                    v: linear(&attn / "v_proj", dim, dim, zero),
                    out: linear(&attn / "out_proj", dim, dim, zero),
                },
                ln2: layer_norm(&path / "ln2", dim, 1e-5),
                fc1: linear(&path / "mlp" / "fc1", dim, config.mlp_dim, zero),
                fc2: linear(&path / "mlp" / "fc2", config.mlp_dim, dim, zero),
            }
        }
    }

    fn forward(&self, input: &Tensor, config: VitConfig, train: bool, oxide: bool) -> Tensor {
        let x = input
            + self.attention.forward(
                &input.apply(&self.ln1),
                config.num_heads,
                config.dropout,
                train,
                oxide,
            );
        let y = x
            .apply(&self.ln2)
            .apply(&self.fc1)
            .gelu("none")
            .dropout(config.dropout, train)
            .apply(&self.fc2)
            .dropout(config.dropout, train);
        x + y
    }
}

#[derive(Debug)]
pub struct VisionTransformer {
    config: VitConfig,
    flash_attention: bool,
    patch_embed: nn::Conv2D,
    class_token: Tensor,
    pos_embed: Tensor,
    encoder_layers: Vec<EncoderLayer>,
    ln: nn::LayerNorm,
    fc: nn::Linear,
}

impl VisionTransformer {
    /// Builds the research ViT. Inputs have shape [batch, in_ch, img_size, img_size].
    pub fn new(path: &nn::Path<'_>, config: VitConfig) -> Self {
        Self::build(path, config, false)
    }

    fn build(path: &nn::Path<'_>, config: VitConfig, imagenet: bool) -> Self {
        assert!(
            config.img_size > 0
                && config.patch_size > 0
                && config.img_size % config.patch_size == 0,
            "img_size must be positive and divisible by a positive patch_size"
        );
        let dim = config.embed_dim;
        assert!(
            dim > 0 && config.num_heads > 0 && dim % config.num_heads == 0,
            "embed_dim must be positive and divisible by a positive num_heads"
        );
        assert!(config.in_ch > 0 && config.mlp_dim > 0 && config.num_classes > 0);
        assert!((0.0..=1.0).contains(&config.dropout));
        let patch_area = config.patch_size.pow(2);
        let patches = (config.img_size / config.patch_size).pow(2);
        let zero = nn::Init::Const(0.0);
        let patch_path = if imagenet {
            path.clone()
        } else {
            path / "patch_embed"
        };
        let conv_name = if imagenet { "conv_proj" } else { "patch_embed" };
        let mut patch_embed = nn::conv2d(
            &patch_path / conv_name,
            config.in_ch,
            dim,
            config.patch_size,
            nn::ConvConfig {
                stride: config.patch_size,
                ws_init: if imagenet {
                    zero
                } else {
                    xavier(config.in_ch * patch_area, dim * patch_area)
                },
                bs_init: zero,
                ..Default::default()
            },
        );
        let mut class_token = patch_path.zeros("class_token", &[1, 1, dim]);
        let pos_shape = [1, patches + 1, dim];
        let (pos_embed, layer_path, norm_path, fc_path, eps) = if imagenet {
            trunc_normal(
                &mut patch_embed.ws,
                1.0 / ((config.in_ch * patch_area) as f64).sqrt(),
            );
            let encoder = path / "encoder";
            (
                encoder.randn("pos_embedding", &pos_shape, 0.0, 0.02),
                &encoder / "layers",
                &encoder / "ln",
                path / "heads" / "head",
                1e-6,
            )
        } else {
            let mut pos_embed = patch_path.zeros("pos_embed", &pos_shape);
            trunc_normal(&mut class_token, 0.02);
            trunc_normal(&mut pos_embed, 0.02);
            (
                pos_embed,
                path / "encoder_layers",
                path / "ln",
                path / "fc",
                1e-5,
            )
        };
        let encoder_layers = (0..config.num_layers)
            .map(|index| {
                let layer = if imagenet {
                    &layer_path / format!("encoder_layer_{index}")
                } else {
                    &layer_path / index
                };
                EncoderLayer::new(layer, config, imagenet)
            })
            .collect();
        let head_weight = if imagenet {
            zero
        } else {
            xavier(dim, config.num_classes)
        };
        Self {
            config,
            flash_attention: false,
            patch_embed,
            class_token,
            pos_embed,
            encoder_layers,
            ln: layer_norm(norm_path, dim, eps),
            fc: nn::linear(
                fc_path,
                dim,
                config.num_classes,
                nn::LinearConfig {
                    ws_init: head_weight,
                    bs_init: Some(zero),
                    bias: true,
                },
            ),
        }
    }

    /// Enable CUDA Oxide attention for supported low-precision projections.
    /// Separate attention with training-time attention dropout uses tch.
    pub fn with_flash_attention(mut self) -> Self {
        self.flash_attention = true;
        self
    }

    /// Returns classification logits and the normalized class-token features.
    pub fn forward_with_features_t(&self, input: &Tensor, train: bool) -> (Tensor, Tensor) {
        let (batch, channels, height, width) = input.size4().expect("ViT expects NCHW input");
        assert_eq!(
            [channels, height, width],
            [
                self.config.in_ch,
                self.config.img_size,
                self.config.img_size
            ],
            "unexpected ViT input shape"
        );
        let patches = input.apply(&self.patch_embed).flatten(2, 3).transpose(1, 2);
        let class_token = self.class_token.expand([batch, -1, -1], false);
        let mut tokens = (Tensor::cat(&[class_token, patches], 1) + &self.pos_embed)
            .dropout(self.config.dropout, train);
        for layer in &self.encoder_layers {
            tokens = layer.forward(&tokens, self.config, train, self.flash_attention);
        }
        let features = tokens.apply(&self.ln).select(1, 0);
        (features.apply(&self.fc), features)
    }
}

impl ModuleT for VisionTransformer {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.forward_with_features_t(input, train).0
    }
}

/// Builds the CIFAR ViT with a fourfold MLP expansion. The Python preset uses embed_dim=128.
pub fn vit_tiny(path: &nn::Path<'_>, num_classes: i64, embed_dim: i64) -> VisionTransformer {
    VisionTransformer::new(
        path,
        VitConfig {
            num_classes,
            embed_dim,
            mlp_dim: 4 * embed_dim,
            ..Default::default()
        },
    )
}

/// Alias for the research CIFAR ViT.
pub fn vit(path: &nn::Path<'_>, num_classes: i64, embed_dim: i64) -> VisionTransformer {
    vit_tiny(path, num_classes, embed_dim)
}

macro_rules! imagenet_variant {
    ($name:ident, $patch:expr, $layers:expr, $heads:expr, $dim:expr) => {
        /// Builds the torchvision variant for 224×224 images with randomly initialized weights.
        pub fn $name(path: &nn::Path<'_>, num_classes: i64) -> VisionTransformer {
            VisionTransformer::build(
                path,
                VitConfig {
                    img_size: 224,
                    patch_size: $patch,
                    in_ch: 3,
                    embed_dim: $dim,
                    num_heads: $heads,
                    num_layers: $layers,
                    mlp_dim: 4 * $dim,
                    num_classes,
                    dropout: 0.0,
                },
                true,
            )
        }
    };
}

imagenet_variant!(vit_b_16, 16, 12, 12, 768);
imagenet_variant!(vit_b_32, 32, 12, 12, 768);
imagenet_variant!(vit_l_16, 16, 24, 16, 1024);
imagenet_variant!(vit_l_32, 32, 24, 16, 1024);
imagenet_variant!(vit_h_14, 14, 32, 16, 1280);
