//! Dropout modules that respect the `ModuleT` training flag.

use tch::{Tensor, nn};

macro_rules! dropout {
    ($($name:ident => $method:ident),+ $(,)?) => { $(
        #[derive(Debug, Clone, Copy)]
        pub struct $name { pub p: f64 }

        impl Default for $name {
            fn default() -> Self { Self { p: 0.5 } }
        }

        impl nn::ModuleT for $name {
            fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
                xs.$method(self.p, train)
            }
        }
    )+ };
}

dropout! {
    Dropout => dropout,
    AlphaDropout => alpha_dropout,
    FeatureAlphaDropout => feature_alpha_dropout,
}

#[derive(Debug, Clone, Copy)]
pub struct ChannelDropout<const D: usize> {
    pub p: f64,
}

pub type Dropout1d = ChannelDropout<1>;
pub type Dropout2d = ChannelDropout<2>;
pub type Dropout3d = ChannelDropout<3>;

impl<const D: usize> Default for ChannelDropout<D> {
    fn default() -> Self {
        Self { p: 0.5 }
    }
}

impl<const D: usize> nn::ModuleT for ChannelDropout<D> {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        assert!(
            (1..=3).contains(&D) && (D + 1..=D + 2).contains(&xs.dim()),
            "invalid rank for channel dropout"
        );
        // PyTorch Dropout2d interprets rank-three input as [N,C,L].
        if xs.dim() == D + 1 && D != 2 {
            xs.unsqueeze(0)
                .feature_dropout(self.p, train)
                .squeeze_dim(0)
        } else {
            xs.feature_dropout(self.p, train)
        }
    }
}
