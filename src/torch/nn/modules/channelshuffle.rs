//! Channel-group rearrangement.

use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct ChannelShuffle {
    pub groups: i64,
}

impl nn::Module for ChannelShuffle {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.channel_shuffle(self.groups)
    }
}
