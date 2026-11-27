//! Reusable layers organized by the corresponding PyTorch `torch.nn.modules` files.

use anyhow::Result;
use tch::{Tensor, nn};

pub mod activation;
pub mod channelshuffle;
pub mod dropout;
pub mod flatten;
pub mod fold;
pub mod instancenorm;
pub mod linear;
pub mod loss;
pub mod normalization;
pub mod padding;
pub mod pixelshuffle;
pub mod pooling;
pub mod rnn;
pub mod sparse;
pub mod transformer;

pub use activation::*;
pub use channelshuffle::*;
pub use dropout::*;
pub use flatten::*;
pub use fold::*;
pub use instancenorm::*;
pub use linear::*;
pub use loss::*;
pub use normalization::*;
pub use padding::*;
pub use pixelshuffle::*;
pub use pooling::*;
pub use rnn::*;
pub use sparse::*;
pub use transformer::*;

fn copy_optional(target: &mut Option<Tensor>, source: &Option<Tensor>) -> Result<()> {
    if let (Some(target), Some(source)) = (target, source) {
        target.f_copy_(source)?;
    }
    Ok(())
}

fn copy_linear(target: &mut nn::Linear, source: &nn::Linear) -> Result<()> {
    target.ws.f_copy_(&source.ws)?;
    copy_optional(&mut target.bs, &source.bs)
}

#[cfg(test)]
mod module_tests;
