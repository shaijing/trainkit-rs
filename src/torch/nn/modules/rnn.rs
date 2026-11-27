//! Elman RNN and recurrent cells backed by ATen.

use anyhow::{Result, ensure};
use tch::{Tensor, nn};

#[derive(Debug, Clone, Copy, Default)]
pub enum RnnNonlinearity {
    #[default]
    Tanh,
    Relu,
}

#[derive(Debug)]
struct CellWeights {
    weight_ih: Tensor,
    weight_hh: Tensor,
    bias_ih: Option<Tensor>,
    bias_hh: Option<Tensor>,
}

impl CellWeights {
    fn new(
        path: &nn::Path<'_>,
        input: i64,
        hidden: i64,
        gates: i64,
        bias: bool,
        suffix: &str,
    ) -> Result<Self> {
        ensure!(
            input > 0 && hidden > 0,
            "recurrent dimensions must be positive"
        );
        let rows = hidden
            .checked_mul(gates)
            .ok_or_else(|| anyhow::anyhow!("recurrent dimension overflow"))?;
        let bound = (hidden as f64).sqrt().recip();
        let init = nn::Init::Uniform {
            lo: -bound,
            up: bound,
        };
        let var = |name, dims: &[i64]| path.f_var(&format!("{name}{suffix}"), dims, init);
        Ok(Self {
            weight_ih: var("weight_ih", &[rows, input])?,
            weight_hh: var("weight_hh", &[rows, hidden])?,
            bias_ih: bias.then(|| var("bias_ih", &[rows])).transpose()?,
            bias_hh: bias.then(|| var("bias_hh", &[rows])).transpose()?,
        })
    }

    fn append<'a>(&'a self, params: &mut Vec<&'a Tensor>) {
        params.extend([&self.weight_ih, &self.weight_hh]);
        params.extend(self.bias_ih.iter());
        params.extend(self.bias_hh.iter());
    }
}

fn batched(tensor: &Tensor, hidden: Option<&Tensor>, width: i64) -> Result<(Tensor, Tensor, bool)> {
    let rank = tensor.dim();
    ensure!(
        rank == 1 || rank == 2,
        "recurrent cell input must be rank one or two"
    );
    let unbatched = rank == 1;
    let input = if unbatched {
        tensor.f_unsqueeze(0)?
    } else {
        tensor.shallow_clone()
    };
    let batch = input.size()[0];
    let hidden = if let Some(hidden) = hidden {
        let expected = if unbatched {
            vec![width]
        } else {
            vec![batch, width]
        };
        ensure!(
            hidden.size() == expected,
            "recurrent cell state shape mismatch"
        );
        if unbatched {
            hidden.f_unsqueeze(0)?
        } else {
            hidden.shallow_clone()
        }
    } else {
        Tensor::f_zeros([batch, width], (input.f_kind()?, input.device()))?
    };
    Ok((input, hidden, unbatched))
}

fn unwrap_batch(output: Tensor, unbatched: bool, dim: i64) -> Result<Tensor> {
    Ok(if unbatched {
        output.f_squeeze_dim(dim)?
    } else {
        output
    })
}

#[derive(Debug)]
pub struct RnnCell {
    weights: CellWeights,
    hidden_size: i64,
    nonlinearity: RnnNonlinearity,
}

impl RnnCell {
    pub fn new(
        path: &nn::Path<'_>,
        input_size: i64,
        hidden_size: i64,
        bias: bool,
        nonlinearity: RnnNonlinearity,
    ) -> Result<Self> {
        Ok(Self {
            weights: CellWeights::new(path, input_size, hidden_size, 1, bias, "")?,
            hidden_size,
            nonlinearity,
        })
    }

    pub fn f_forward(&self, input: &Tensor, hidden: Option<&Tensor>) -> Result<Tensor> {
        let (input, hidden, unbatched) = batched(input, hidden, self.hidden_size)?;
        let w = &self.weights;
        let output = match self.nonlinearity {
            RnnNonlinearity::Tanh => input.f_rnn_tanh_cell(
                &hidden,
                &w.weight_ih,
                &w.weight_hh,
                w.bias_ih.as_ref(),
                w.bias_hh.as_ref(),
            )?,
            RnnNonlinearity::Relu => input.f_rnn_relu_cell(
                &hidden,
                &w.weight_ih,
                &w.weight_hh,
                w.bias_ih.as_ref(),
                w.bias_hh.as_ref(),
            )?,
        };
        unwrap_batch(output, unbatched, 0)
    }
}

#[derive(Debug)]
pub struct GruCell {
    weights: CellWeights,
    hidden_size: i64,
}

impl GruCell {
    pub fn new(path: &nn::Path<'_>, input_size: i64, hidden_size: i64, bias: bool) -> Result<Self> {
        Ok(Self {
            weights: CellWeights::new(path, input_size, hidden_size, 3, bias, "")?,
            hidden_size,
        })
    }

    pub fn f_forward(&self, input: &Tensor, hidden: Option<&Tensor>) -> Result<Tensor> {
        let (input, hidden, unbatched) = batched(input, hidden, self.hidden_size)?;
        let w = &self.weights;
        let output = input.f_gru_cell(
            &hidden,
            &w.weight_ih,
            &w.weight_hh,
            w.bias_ih.as_ref(),
            w.bias_hh.as_ref(),
        )?;
        unwrap_batch(output, unbatched, 0)
    }
}

#[derive(Debug)]
pub struct LstmCell {
    weights: CellWeights,
    hidden_size: i64,
}

impl LstmCell {
    pub fn new(path: &nn::Path<'_>, input_size: i64, hidden_size: i64, bias: bool) -> Result<Self> {
        Ok(Self {
            weights: CellWeights::new(path, input_size, hidden_size, 4, bias, "")?,
            hidden_size,
        })
    }

    pub fn f_forward(
        &self,
        input: &Tensor,
        state: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor)> {
        let (input, hidden, unbatched) = batched(input, state.map(|s| s.0), self.hidden_size)?;
        let cell = if let Some((_, cell)) = state {
            let expected = if unbatched {
                vec![self.hidden_size]
            } else {
                hidden.size()
            };
            ensure!(cell.size() == expected, "LSTM cell state shape mismatch");
            if unbatched {
                cell.f_unsqueeze(0)?
            } else {
                cell.shallow_clone()
            }
        } else {
            hidden.f_zeros_like()?
        };
        let w = &self.weights;
        let (hidden, cell) = input.f_lstm_cell(
            &[&hidden, &cell],
            &w.weight_ih,
            &w.weight_hh,
            w.bias_ih.as_ref(),
            w.bias_hh.as_ref(),
        )?;
        Ok((
            unwrap_batch(hidden, unbatched, 0)?,
            unwrap_batch(cell, unbatched, 0)?,
        ))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RnnConfig {
    pub num_layers: i64,
    pub dropout: f64,
    pub bias: bool,
    pub bidirectional: bool,
    pub batch_first: bool,
    pub nonlinearity: RnnNonlinearity,
}

impl Default for RnnConfig {
    fn default() -> Self {
        Self {
            num_layers: 1,
            dropout: 0.0,
            bias: true,
            bidirectional: false,
            batch_first: false,
            nonlinearity: Default::default(),
        }
    }
}

/// Multilayer Elman RNN for batched or unbatched dense sequences.
#[derive(Debug)]
pub struct Rnn {
    weights: Vec<CellWeights>,
    hidden_size: i64,
    config: RnnConfig,
}

impl Rnn {
    pub fn new(
        path: &nn::Path<'_>,
        input_size: i64,
        hidden_size: i64,
        config: RnnConfig,
    ) -> Result<Self> {
        ensure!(
            config.num_layers > 0 && (0.0..=1.0).contains(&config.dropout),
            "invalid RNN configuration"
        );
        let directions = if config.bidirectional { 2 } else { 1 };
        let width = hidden_size
            .checked_mul(directions)
            .ok_or_else(|| anyhow::anyhow!("RNN width overflow"))?;
        let mut weights = Vec::new();
        for layer in 0..config.num_layers {
            let layer_input = if layer == 0 { input_size } else { width };
            for direction in 0..directions {
                let reverse = if direction == 0 { "" } else { "_reverse" };
                weights.push(CellWeights::new(
                    path,
                    layer_input,
                    hidden_size,
                    1,
                    config.bias,
                    &format!("_l{layer}{reverse}"),
                )?);
            }
        }
        Ok(Self {
            weights,
            hidden_size,
            config,
        })
    }

    pub fn f_forward_t(
        &self,
        input: &Tensor,
        hidden: Option<&Tensor>,
        train: bool,
    ) -> Result<(Tensor, Tensor)> {
        let config = self.config;
        ensure!(
            (2..=3).contains(&input.dim()),
            "RNN input must be rank two or three"
        );
        let unbatched = input.dim() == 2;
        let batch_first = config.batch_first && !unbatched;
        let input = if unbatched {
            input.f_unsqueeze(1)?
        } else {
            input.shallow_clone()
        };
        let batch = input.size()[usize::from(!batch_first)];
        let layers = i64::try_from(self.weights.len())?;
        let hidden = if let Some(hidden) = hidden {
            let expected = if unbatched {
                vec![layers, self.hidden_size]
            } else {
                vec![layers, batch, self.hidden_size]
            };
            ensure!(hidden.size() == expected, "RNN state shape mismatch");
            if unbatched {
                hidden.f_unsqueeze(1)?
            } else {
                hidden.shallow_clone()
            }
        } else {
            Tensor::f_zeros(
                [layers, batch, self.hidden_size],
                (input.f_kind()?, input.device()),
            )?
        };
        let mut params = Vec::new();
        for weight in &self.weights {
            weight.append(&mut params);
        }
        let (output, hidden) = match config.nonlinearity {
            RnnNonlinearity::Tanh => input.f_rnn_tanh(
                &hidden,
                &params,
                config.bias,
                config.num_layers,
                config.dropout,
                train,
                config.bidirectional,
                batch_first,
            )?,
            RnnNonlinearity::Relu => input.f_rnn_relu(
                &hidden,
                &params,
                config.bias,
                config.num_layers,
                config.dropout,
                train,
                config.bidirectional,
                batch_first,
            )?,
        };
        Ok((
            unwrap_batch(output, unbatched, 1)?,
            unwrap_batch(hidden, unbatched, 1)?,
        ))
    }
}
