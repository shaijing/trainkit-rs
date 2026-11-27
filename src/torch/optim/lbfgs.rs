//! Limited-memory BFGS with fixed steps or strong-Wolfe line search.

use std::collections::VecDeque;

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use tch::{Tensor, nn, no_grad, with_grad};

use super::adaptive::nonnegative;
use super::checkpoint::{CheckpointState, next_tensor};
use super::{Optimizer, validate_new_params, var_store_groups};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineSearch {
    StrongWolfe,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LbfgsConfig {
    pub lr: f64,
    pub max_iter: usize,
    pub max_eval: Option<usize>,
    pub tolerance_grad: f64,
    pub tolerance_change: f64,
    pub history_size: usize,
    pub line_search: Option<LineSearch>,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            lr: 1.0,
            max_iter: 20,
            max_eval: None,
            tolerance_grad: 1e-7,
            tolerance_change: 1e-9,
            history_size: 100,
            line_search: None,
        }
    }
}

impl LbfgsConfig {
    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr", self.lr),
            ("gradient tolerance", self.tolerance_grad),
            ("change tolerance", self.tolerance_change),
        ])?;
        ensure!(
            self.max_iter > 0 && self.max_eval != Some(0) && self.history_size > 0,
            "LBFGS requires positive iteration, evaluation and history limits"
        );
        Ok(())
    }

    fn evaluations(self) -> usize {
        self.max_eval
            .unwrap_or(self.max_iter.saturating_add(self.max_iter / 4))
    }
}

#[derive(Debug)]
struct Previous {
    gradient: Tensor,
    direction: Tensor,
    step_size: f64,
}

#[derive(Debug)]
struct Curvature {
    gradient_change: Tensor,
    displacement: Tensor,
    reciprocal: f64,
}

#[derive(Debug)]
pub struct LbfgsState {
    pub config: LbfgsConfig,
    pub iterations: u64,
    pub evaluations: u64,
    previous: Option<Previous>,
    history: VecDeque<Curvature>,
    hessian_scale: f64,
}

#[derive(Serialize, Deserialize)]
pub struct LbfgsMetadata {
    config: LbfgsConfig,
    iterations: u64,
    evaluations: u64,
    previous_step_size: Option<f64>,
    reciprocals: Vec<f64>,
    hessian_scale: f64,
}

impl CheckpointState for LbfgsState {
    type Metadata = LbfgsMetadata;

    fn kind() -> String {
        "lbfgs".into()
    }

    fn into_parts(self, tensors: &mut Vec<Tensor>) -> Self::Metadata {
        let previous_step_size = self.previous.map(|prev| {
            tensors.extend([prev.gradient, prev.direction]);
            prev.step_size
        });
        let reciprocals = self
            .history
            .into_iter()
            .map(|entry| {
                tensors.extend([entry.gradient_change, entry.displacement]);
                entry.reciprocal
            })
            .collect();
        LbfgsMetadata {
            config: self.config,
            iterations: self.iterations,
            evaluations: self.evaluations,
            previous_step_size,
            reciprocals,
            hessian_scale: self.hessian_scale,
        }
    }

    fn from_parts(metadata: Self::Metadata, tensors: &mut VecDeque<Tensor>) -> Result<Self> {
        let previous = metadata
            .previous_step_size
            .map(|step_size| -> Result<_> {
                Ok(Previous {
                    gradient: next_tensor(tensors)?,
                    direction: next_tensor(tensors)?,
                    step_size,
                })
            })
            .transpose()?;
        let history = metadata
            .reciprocals
            .into_iter()
            .map(|reciprocal| -> Result<_> {
                Ok(Curvature {
                    gradient_change: next_tensor(tensors)?,
                    displacement: next_tensor(tensors)?,
                    reciprocal,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config: metadata.config,
            iterations: metadata.iterations,
            evaluations: metadata.evaluations,
            previous,
            history,
            hessian_scale: metadata.hessian_scale,
        })
    }
}

impl LbfgsState {
    fn map_tensors(&self, mut copy: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Self> {
        let previous = self
            .previous
            .as_ref()
            .map(|p| -> Result<_> {
                Ok(Previous {
                    gradient: copy(&p.gradient)?,
                    direction: copy(&p.direction)?,
                    step_size: p.step_size,
                })
            })
            .transpose()?;
        let history = self
            .history
            .iter()
            .map(|entry| -> Result<_> {
                Ok(Curvature {
                    gradient_change: copy(&entry.gradient_change)?,
                    displacement: copy(&entry.displacement)?,
                    reciprocal: entry.reciprocal,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            config: self.config,
            iterations: self.iterations,
            evaluations: self.evaluations,
            previous,
            history,
            hessian_scale: self.hessian_scale,
        })
    }

    fn direction(&mut self, gradient: &Tensor) -> Result<Tensor> {
        if let Some(prev) = &self.previous {
            let change = gradient.f_sub(&prev.gradient)?;
            let displacement = prev.direction.f_mul_scalar(prev.step_size)?;
            let curvature = dot(&change, &displacement)?;
            if curvature > 1e-10 {
                self.hessian_scale = curvature / dot(&change, &change)?;
                if self.history.len() == self.config.history_size {
                    self.history.pop_front();
                }
                self.history.push_back(Curvature {
                    gradient_change: change,
                    displacement,
                    reciprocal: curvature.recip(),
                });
            }
        }
        let mut direction = gradient.f_neg()?;
        let mut alpha = Vec::with_capacity(self.history.len());
        for entry in self.history.iter().rev() {
            let a = dot(&entry.displacement, &direction)? * entry.reciprocal;
            direction = direction.f_sub(&entry.gradient_change.f_mul_scalar(a)?)?;
            alpha.push(a);
        }
        direction = direction.f_mul_scalar(self.hessian_scale)?;
        for (entry, a) in self.history.iter().zip(alpha.into_iter().rev()) {
            let b = dot(&entry.gradient_change, &direction)? * entry.reciprocal;
            direction = direction.f_add(&entry.displacement.f_mul_scalar(a - b)?)?;
        }
        Ok(direction)
    }
}

/// LBFGS operates on one parameter group on one device. Each evaluation calls
/// the closure with gradients enabled and runs backward on its scalar loss.
pub struct Lbfgs {
    params: Vec<Tensor>,
    state: LbfgsState,
}

impl Lbfgs {
    pub fn new(params: impl IntoIterator<Item = Tensor>, config: LbfgsConfig) -> Result<Self> {
        config.validate()?;
        let params: Vec<_> = params.into_iter().collect();
        let first = params
            .first()
            .ok_or_else(|| anyhow!("LBFGS requires parameters"))?;
        for p in &params {
            ensure!(
                p.defined()
                    && p.requires_grad()
                    && p.is_leaf()
                    && !p.is_sparse()
                    && !p.is_mkldnn()
                    && (p.is_floating_point() || p.is_complex()),
                "LBFGS requires dense floating-point or complex trainable leaf tensors"
            );
            ensure!(
                p.device() == first.device(),
                "LBFGS parameters must be on one device"
            );
        }
        ensure!(
            params.iter().any(|p| p.numel() > 0),
            "LBFGS requires nonempty parameters"
        );
        validate_new_params(std::iter::empty(), &params)?;
        Ok(Self {
            params,
            state: LbfgsState {
                config,
                iterations: 0,
                evaluations: 0,
                previous: None,
                history: VecDeque::new(),
                hessian_scale: 1.0,
            },
        })
    }

    pub fn build(vars: &nn::VarStore, config: LbfgsConfig) -> Result<Self> {
        let mut groups = var_store_groups(vars, config)?
            .into_iter()
            .filter(|g| !g.0.is_empty());
        let (params, _) = groups
            .next()
            .ok_or_else(|| anyhow!("LBFGS requires parameters"))?;
        ensure!(
            groups.next().is_none(),
            "LBFGS supports one parameter group"
        );
        Self::new(params, config)
    }

    fn flatten_parameters(&self) -> Result<Tensor> {
        let views = self
            .params
            .iter()
            .map(|p| Ok(real(p)?.f_reshape([-1])?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::f_cat(&views, 0)?)
    }

    fn evaluate(
        &mut self,
        closure: &mut dyn FnMut() -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.zero_grad();
        let loss = with_grad(|| -> Result<_> {
            let loss = closure()?;
            ensure!(loss.numel() == 1, "LBFGS closure must return a scalar loss");
            loss.f_backward()?;
            Ok(loss.f_detach()?)
        })?;
        let mut grads = Vec::new();
        for p in &self.params {
            let g = p.f_grad()?;
            let g = if !g.defined() {
                p.f_zeros_like()?
            } else if g.is_sparse() {
                g.f_to_dense(None, false)?
            } else {
                g
            };
            grads.push(real(&g)?.f_reshape([-1])?);
        }
        Ok((loss, Tensor::f_cat(&grads, 0)?))
    }

    fn write_flat(&mut self, flat: &Tensor) -> Result<()> {
        let mut offset = 0;
        for p in &mut self.params {
            let mut view = real(p)?;
            let count = i64::try_from(view.numel())?;
            let value = flat.f_narrow(0, offset, count)?.f_reshape(view.size())?;
            view.f_copy_(&value)?;
            offset += count;
        }
        Ok(())
    }

    fn optimize(
        &mut self,
        closure: &mut dyn FnMut() -> Result<Tensor>,
        state: &mut LbfgsState,
    ) -> Result<Tensor> {
        let config = state.config;
        let (original_loss, mut gradient) = self.evaluate(closure)?;
        let mut loss = original_loss.f_double_value(&[])?;
        let mut evaluations = 1usize;
        for index in 0..config.max_iter {
            if max_abs(&gradient)? <= config.tolerance_grad {
                break;
            }
            state.iterations = state
                .iterations
                .checked_add(1)
                .ok_or_else(|| anyhow!("LBFGS iteration overflow"))?;
            let direction = state.direction(&gradient)?;
            let slope = dot(&gradient, &direction)?;
            let mut step_size = config.lr;
            if state.iterations == 1 {
                step_size *= gradient
                    .f_abs()?
                    .f_sum(None)?
                    .f_double_value(&[])?
                    .recip()
                    .min(1.0);
            }
            if slope > -config.tolerance_change || step_size == 0.0 {
                state.previous = Some(Previous {
                    gradient,
                    direction,
                    step_size: 0.0,
                });
                break;
            }
            let point = self.flatten_parameters()?;
            let old_loss = loss;
            let old_gradient = gradient.shallow_clone();
            if config.line_search.is_some() {
                let budget = config.evaluations().saturating_sub(evaluations);
                if budget == 0 {
                    state.previous = Some(Previous {
                        gradient,
                        direction,
                        step_size: 0.0,
                    });
                    break;
                }
                let origin = Trial {
                    step: 0.0,
                    loss,
                    slope,
                    gradient,
                };
                let end = strong_wolfe(origin, step_size, max_abs(&direction)?, budget, |step| {
                    self.write_flat(&point.f_add(&direction.f_mul_scalar(step)?)?)?;
                    evaluations += 1;
                    let (loss, gradient) = self.evaluate(closure)?;
                    Ok(Trial {
                        step,
                        loss: loss.f_double_value(&[])?,
                        slope: dot(&gradient, &direction)?,
                        gradient,
                    })
                })?;
                step_size = end.step;
                loss = end.loss;
                gradient = end.gradient;
                self.write_flat(&point.f_add(&direction.f_mul_scalar(step_size)?)?)?;
            } else {
                self.write_flat(&point.f_add(&direction.f_mul_scalar(step_size)?)?)?;
                if index + 1 < config.max_iter && evaluations < config.evaluations() {
                    let (new_loss, new_gradient) = self.evaluate(closure)?;
                    loss = new_loss.f_double_value(&[])?;
                    gradient = new_gradient;
                    evaluations += 1;
                }
            }
            let movement = max_abs(&direction)? * step_size.abs();
            state.previous = Some(Previous {
                gradient: old_gradient,
                direction,
                step_size,
            });
            if evaluations >= config.evaluations()
                || movement <= config.tolerance_change
                || (loss - old_loss).abs() < config.tolerance_change
            {
                break;
            }
        }
        state.evaluations = state
            .evaluations
            .checked_add(evaluations as u64)
            .ok_or_else(|| anyhow!("LBFGS evaluation counter overflow"))?;
        Ok(original_loss)
    }
}

impl Optimizer for Lbfgs {
    type State = LbfgsState;
    type GroupConfig = LbfgsConfig;

    fn add_param_group(&mut self, _params: Vec<Tensor>, _config: LbfgsConfig) -> Result<usize> {
        bail!("LBFGS supports one parameter group")
    }

    fn zero_grad(&mut self) {
        for p in &mut self.params {
            p.zero_grad();
        }
    }

    fn trainable_variables(&self) -> Vec<Tensor> {
        self.params.iter().map(Tensor::shallow_clone).collect()
    }

    fn set_lr_group(&mut self, group: usize, lr: f64) -> Result<()> {
        ensure!(group == 0, "LBFGS only has parameter group 0");
        nonnegative(&[("lr", lr)])?;
        self.state.config.lr = lr;
        Ok(())
    }

    fn step(
        &mut self,
        loss_fn: Option<&mut dyn FnMut() -> Result<Tensor>>,
    ) -> Result<Option<Tensor>> {
        let closure = loss_fn.ok_or_else(|| anyhow!("LBFGS requires a loss closure"))?;
        no_grad(|| {
            let original = self.flatten_parameters()?;
            let mut state = self.state.map_tensors(|t| Ok(t.shallow_clone()))?;
            match self.optimize(closure, &mut state) {
                Ok(loss) => {
                    self.state = state;
                    Ok(Some(loss))
                }
                Err(error) => {
                    self.write_flat(&original)?;
                    self.zero_grad();
                    Err(error)
                }
            }
        })
    }

    fn state_dict(&self) -> Result<LbfgsState> {
        self.state.map_tensors(|t| Ok(t.f_detach_copy()?))
    }

    fn load_state_dict(&mut self, state: &LbfgsState) -> Result<()> {
        state.config.validate()?;
        ensure!(
            (state.iterations > 0) == state.previous.is_some()
                && state.history.len() <= state.config.history_size
                && state.hessian_scale.is_finite()
                && state.hessian_scale > 0.0,
            "invalid LBFGS state"
        );
        if let Some(previous) = &state.previous {
            nonnegative(&[("previous step", previous.step_size)])?;
        }
        ensure!(
            state
                .history
                .iter()
                .all(|h| h.reciprocal.is_finite() && h.reciprocal > 0.0),
            "invalid LBFGS curvature history"
        );
        let flat = self.flatten_parameters()?;
        let restored = state.map_tensors(|t| {
            ensure!(
                t.defined()
                    && !t.is_sparse()
                    && t.size() == flat.size()
                    && t.f_kind()? == flat.f_kind()?,
                "invalid LBFGS history tensor"
            );
            Ok(t.f_detach_copy()?.f_to_device(flat.device())?)
        })?;
        self.state = restored;
        Ok(())
    }
}

fn real(t: &Tensor) -> Result<Tensor> {
    if t.is_complex() {
        Ok(t.f_view_as_real()?)
    } else {
        Ok(t.shallow_clone())
    }
}

fn dot(a: &Tensor, b: &Tensor) -> Result<f64> {
    Ok(a.f_dot(b)?.f_double_value(&[])?)
}

fn max_abs(t: &Tensor) -> Result<f64> {
    Ok(t.f_abs()?.f_max()?.f_double_value(&[])?)
}

struct Trial {
    step: f64,
    loss: f64,
    slope: f64,
    gradient: Tensor,
}

fn interpolate(a: &Trial, b: &Trial, min: f64, max: f64) -> f64 {
    let (a, b) = if a.step <= b.step { (a, b) } else { (b, a) };
    let d = a.slope + b.slope - 3.0 * (a.loss - b.loss) / (a.step - b.step);
    let root = (d * d - a.slope * b.slope).sqrt();
    let step = b.step - (b.step - a.step) * (b.slope + root - d) / (b.slope - a.slope + 2.0 * root);
    if step.is_finite() {
        step.clamp(min, max)
    } else {
        (min + max) * 0.5
    }
}

fn strong_wolfe(
    origin: Trial,
    initial_step: f64,
    direction_norm: f64,
    budget: usize,
    mut evaluate: impl FnMut(f64) -> Result<Trial>,
) -> Result<Trial> {
    let mut remaining = budget.min(25);
    let origin_loss = origin.loss;
    let origin_slope = origin.slope;
    let sufficient_decrease =
        |p: &Trial| p.loss.is_finite() && p.loss <= origin_loss + 1e-4 * p.step * origin_slope;
    let curvature = |p: &Trial| p.slope.abs() <= -0.9 * origin_slope;

    let mut previous = origin;
    let mut step = initial_step;
    let (mut low, mut high) = loop {
        let trial = evaluate(step)?;
        remaining -= 1;
        if !sufficient_decrease(&trial) || (previous.step != 0.0 && trial.loss >= previous.loss) {
            break (previous, trial);
        }
        if curvature(&trial) || remaining == 0 {
            return Ok(trial);
        }
        if trial.slope >= 0.0 {
            break (trial, previous);
        }
        let lower = trial.step + 0.01 * (trial.step - previous.step);
        let upper = trial.step * 10.0;
        step = interpolate(&previous, &trial, lower, upper);
        previous = trial;
    };
    while remaining > 0 {
        let min = low.step.min(high.step);
        let max = low.step.max(high.step);
        let width = max - min;
        if width * direction_norm < 1e-9 {
            break;
        }
        let margin = width * 0.1;
        let step = interpolate(&low, &high, min + margin, max - margin);
        let trial = evaluate(step)?;
        remaining -= 1;
        if !sufficient_decrease(&trial) || trial.loss >= low.loss {
            high = trial;
        } else {
            if curvature(&trial) {
                return Ok(trial);
            }
            if trial.slope * (high.step - low.step) >= 0.0 {
                high = low;
            }
            low = trial;
        }
    }
    Ok(low)
}
