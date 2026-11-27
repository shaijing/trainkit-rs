//! Channel-to-spatial and spatial-to-channel rearrangement.

use tch::{Tensor, nn};

macro_rules! shuffle {
    ($($name:ident, $field:ident => $method:ident),+ $(,)?) => { $(
        #[derive(Debug, Clone, Copy)]
        pub struct $name { pub $field: i64 }
        impl nn::Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor { xs.$method(self.$field) }
        }
    )+ };
}
shuffle! {
    PixelShuffle, upscale_factor => pixel_shuffle,
    PixelUnshuffle, downscale_factor => pixel_unshuffle,
}
