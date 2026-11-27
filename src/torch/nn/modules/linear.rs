//! Bilinear transformations.

use anyhow::{Result, ensure};
use tch::{Tensor, nn};

#[derive(Debug)]
pub struct Bilinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Bilinear {
    pub fn new(path: &nn::Path<'_>, in1: i64, in2: i64, out: i64, bias: bool) -> Result<Self> {
        ensure!(
            in1 > 0 && in2 > 0 && out > 0,
            "bilinear dimensions must be positive"
        );
        let bound = (in1 as f64).sqrt().recip();
        let init = nn::Init::Uniform {
            lo: -bound,
            up: bound,
        };
        Ok(Self {
            weight: path.f_var("weight", &[out, in1, in2], init)?,
            bias: bias.then(|| path.f_var("bias", &[out], init)).transpose()?,
        })
    }

    pub fn f_forward(&self, input1: &Tensor, input2: &Tensor) -> Result<Tensor> {
        Ok(Tensor::f_bilinear(
            input1,
            input2,
            &self.weight,
            self.bias.as_ref(),
        )?)
    }
}

pub(super) fn xavier(input: i64, output: i64) -> nn::Init {
    let bound = (6.0 / (input as f64 + output as f64)).sqrt();
    nn::Init::Uniform {
        lo: -bound,
        up: bound,
    }
}

pub(super) fn reset_matrix(matrix: &mut Tensor) -> Result<()> {
    let (output, input) = matrix.size2()?;
    if let nn::Init::Uniform { lo, up } = xavier(input, output) {
        let _ = matrix.f_uniform_(lo, up)?;
    }
    Ok(())
}
