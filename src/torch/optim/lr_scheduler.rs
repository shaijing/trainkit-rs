//! Learning rate schedules for Torch optimizers.
//!
//! Supply base learning rates explicitly because `tch::nn::Optimizer` exposes
//! setters but no getter. Apply the rates at step zero before the first optimizer
//! update, then advance the scheduler after each batch or epoch, as appropriate.

use std::f64::consts::PI;

use super::Optimizer;
use anyhow::{Result, ensure};

/// Captures and restores a scheduler's progress between training updates.
/// Call the scheduler's `apply` method after loading to update the optimizer.
pub trait SchedulerState {
    type State;

    fn state_dict(&self) -> Result<Self::State>;
    fn load_state_dict(&mut self, state: &Self::State) -> Result<()>;
}

/// Closed-form schedules evaluated against each parameter group's base rate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Schedule {
    Step {
        step_size: u64,
        gamma: f64,
    },
    MultiStep {
        milestones: Vec<u64>,
        gamma: f64,
    },
    Exponential {
        gamma: f64,
    },
    Linear {
        start_factor: f64,
        end_factor: f64,
        steps: u64,
    },
    Polynomial {
        steps: u64,
        power: f64,
    },
    /// Follows the PyTorch cosine curve even beyond `steps`.
    CosineAnnealing {
        steps: u64,
        min_lr: f64,
    },
    CosineWarmRestarts {
        first_cycle_steps: u64,
        cycle_mult: u64,
        min_lr: f64,
    },
    /// Linearly warms up from zero, then decays and holds at the minimum ratio.
    WarmupStableDecay {
        warmup_steps: u64,
        stable_steps: u64,
        decay_steps: u64,
        min_lr_ratio: f64,
        cooldown: Cooldown,
    },
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub enum Cooldown {
    Cosine,
    Linear,
    #[default]
    OneMinusSqrt,
    OneMinusSquare,
}

/// Tracks the current step and rates. Entries correspond to optimizer group
/// indices in order, beginning at zero.
#[derive(Debug, Clone)]
pub struct LrScheduler {
    schedule: Schedule,
    base_lrs: Vec<f64>,
    last_lrs: Vec<f64>,
    step_index: u64,
}

/// The current rates can be recomputed from this state.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LrSchedulerState {
    pub schedule: Schedule,
    pub base_lrs: Vec<f64>,
    pub step_index: u64,
}

impl LrScheduler {
    pub fn new(schedule: Schedule, base_lrs: impl Into<Vec<f64>>) -> Result<Self> {
        let base_lrs = base_lrs.into();
        ensure!(
            !base_lrs.is_empty() && base_lrs.iter().copied().all(nonnegative),
            "base learning rates must be finite and non-negative"
        );
        schedule.validate(&base_lrs)?;
        let mut scheduler = Self {
            schedule,
            last_lrs: base_lrs.clone(),
            base_lrs,
            step_index: 0,
        };
        scheduler.set_step(0);
        Ok(scheduler)
    }

    pub fn last_lrs(&self) -> &[f64] {
        &self.last_lrs
    }

    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Recomputes the rates for an explicit step or epoch, including on resume.
    pub fn set_step(&mut self, step: u64) -> &[f64] {
        self.step_index = step;
        let (weight, floor) = self.schedule.weight_and_floor(step);
        for (lr, &base) in self.last_lrs.iter_mut().zip(&self.base_lrs) {
            *lr = floor + (base - floor) * weight;
        }
        &self.last_lrs
    }

    pub fn step(&mut self) -> &[f64] {
        self.set_step(self.step_index.saturating_add(1))
    }

    /// Writes the current rates to the corresponding existing optimizer groups.
    pub fn apply(&self, optimizer: &mut (impl Optimizer + ?Sized)) -> Result<()> {
        apply_group_lrs(optimizer, self.last_lrs())
    }
}

impl SchedulerState for LrScheduler {
    type State = LrSchedulerState;

    fn state_dict(&self) -> Result<Self::State> {
        Ok(LrSchedulerState {
            schedule: self.schedule.clone(),
            base_lrs: self.base_lrs.clone(),
            step_index: self.step_index,
        })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            state.base_lrs.len() == self.base_lrs.len(),
            "scheduler parameter group count mismatch"
        );
        let mut restored = Self::new(state.schedule.clone(), state.base_lrs.clone())?;
        restored.set_step(state.step_index);
        *self = restored;
        Ok(())
    }
}

impl Schedule {
    fn validate(&self, base_lrs: &[f64]) -> Result<()> {
        match self {
            Self::Step { step_size, gamma } => {
                ensure!(*step_size > 0, "step size must be positive");
                ensure!(unit_interval(*gamma), "gamma must be in [0, 1]");
            }
            Self::MultiStep { milestones, gamma } => {
                ensure!(milestones.is_sorted(), "milestones must be sorted");
                ensure!(unit_interval(*gamma), "gamma must be in [0, 1]");
            }
            Self::Exponential { gamma } => {
                ensure!(unit_interval(*gamma), "gamma must be in [0, 1]");
            }
            Self::Linear {
                start_factor,
                end_factor,
                steps,
            } => {
                ensure!(*steps > 0, "linear schedule steps must be positive");
                ensure!(
                    unit_interval(*start_factor) && unit_interval(*end_factor),
                    "linear factors must be in [0, 1]"
                );
            }
            Self::Polynomial { steps, power } => {
                ensure!(*steps > 0, "polynomial schedule steps must be positive");
                ensure!(
                    power.is_finite() && *power > 0.0,
                    "power must be finite and positive"
                );
            }
            Self::CosineAnnealing { steps, min_lr }
            | Self::CosineWarmRestarts {
                first_cycle_steps: steps,
                min_lr,
                ..
            } => {
                ensure!(*steps > 0, "cosine period must be positive");
                ensure!(
                    nonnegative(*min_lr) && base_lrs.iter().all(|base| min_lr <= base),
                    "minimum learning rate must be finite and between zero and each base rate"
                );
                if let Self::CosineWarmRestarts { cycle_mult, .. } = self {
                    ensure!(*cycle_mult > 0, "cycle multiplier must be positive");
                }
            }
            Self::WarmupStableDecay { min_lr_ratio, .. } => {
                ensure!(
                    unit_interval(*min_lr_ratio),
                    "minimum learning rate ratio must be in [0, 1]"
                );
            }
        }
        Ok(())
    }

    fn weight_and_floor(&self, step: u64) -> (f64, f64) {
        let weight = match self {
            Self::Step { step_size, gamma } => gamma.powf((step / step_size) as f64),
            Self::MultiStep { milestones, gamma } => {
                gamma.powf(milestones.partition_point(|&milestone| milestone <= step) as f64)
            }
            Self::Exponential { gamma } => gamma.powf(step as f64),
            Self::Linear {
                start_factor,
                end_factor,
                steps,
            } => {
                let progress = step.min(*steps) as f64 / *steps as f64;
                start_factor + (end_factor - start_factor) * progress
            }
            Self::Polynomial { steps, power } => {
                let remaining = steps.saturating_sub(step) as f64 / *steps as f64;
                remaining.powf(*power)
            }
            Self::CosineAnnealing { steps, min_lr } => {
                let phase = (step as u128 % (2 * *steps as u128)) as f64 / *steps as f64;
                return (cosine_weight(phase), *min_lr);
            }
            Self::CosineWarmRestarts {
                first_cycle_steps,
                cycle_mult,
                min_lr,
            } => {
                let phase = restart_phase(step, *first_cycle_steps, *cycle_mult);
                return (cosine_weight(phase), *min_lr);
            }
            Self::WarmupStableDecay {
                warmup_steps,
                stable_steps,
                decay_steps,
                min_lr_ratio,
                cooldown,
            } => {
                if step < *warmup_steps {
                    return (step as f64 / *warmup_steps as f64, 0.0);
                }
                let after_warmup = step - warmup_steps;
                if after_warmup < *stable_steps {
                    return (1.0, 0.0);
                }
                let decay_step = after_warmup - stable_steps;
                if decay_step >= *decay_steps {
                    return (*min_lr_ratio, 0.0);
                }
                let progress = decay_step as f64 / *decay_steps as f64;
                let weight = match cooldown {
                    Cooldown::Cosine => cosine_weight(progress),
                    Cooldown::Linear => 1.0 - progress,
                    Cooldown::OneMinusSqrt => 1.0 - progress.sqrt(),
                    Cooldown::OneMinusSquare => 1.0 - progress * progress,
                };
                min_lr_ratio + (1.0 - min_lr_ratio) * weight
            }
        };
        (weight, 0.0)
    }
}

fn cosine_weight(progress: f64) -> f64 {
    0.5 * (1.0 + (PI * progress).cos())
}

fn restart_phase(step: u64, first_cycle_steps: u64, cycle_mult: u64) -> f64 {
    if cycle_mult == 1 {
        return (step % first_cycle_steps) as f64 / first_cycle_steps as f64;
    }
    let mut remaining = step as u128;
    let mut period = first_cycle_steps as u128;
    while remaining >= period {
        remaining -= period;
        period *= cycle_mult as u128;
    }
    remaining as f64 / period as f64
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn unit_interval(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

fn apply_group_lrs(optimizer: &mut (impl Optimizer + ?Sized), lrs: &[f64]) -> Result<()> {
    for (group, &lr) in lrs.iter().enumerate() {
        optimizer.set_lr_group(group, lr)?;
    }
    Ok(())
}

/// Determines whether a smaller or larger metric represents improvement.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub enum PlateauMode {
    #[default]
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum PlateauThreshold {
    Relative(f64),
    Absolute(f64),
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PlateauConfig {
    pub mode: PlateauMode,
    pub factor: f64,
    pub patience: u64,
    pub threshold: PlateauThreshold,
    pub cooldown: u64,
    pub eps: f64,
}

impl Default for PlateauConfig {
    fn default() -> Self {
        Self {
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: PlateauThreshold::Relative(1e-4),
            cooldown: 0,
            eps: 1e-8,
        }
    }
}

/// Reduces each learning rate when a validation metric stops improving.
#[derive(Debug, Clone)]
pub struct ReduceLrOnPlateau {
    config: PlateauConfig,
    last_lrs: Vec<f64>,
    min_lrs: Vec<f64>,
    best: Option<f64>,
    bad_epochs: u64,
    cooldown_remaining: u64,
}

/// Metric history, rates, and configuration required to resume plateau detection.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReduceLrOnPlateauState {
    pub config: PlateauConfig,
    pub last_lrs: Vec<f64>,
    pub min_lrs: Vec<f64>,
    pub best: Option<f64>,
    pub bad_epochs: u64,
    pub cooldown_remaining: u64,
}

impl ReduceLrOnPlateau {
    /// Supply one minimum rate per parameter group, in group-index order.
    pub fn new(
        config: PlateauConfig,
        initial_lrs: impl Into<Vec<f64>>,
        min_lrs: impl Into<Vec<f64>>,
    ) -> Result<Self> {
        let last_lrs = initial_lrs.into();
        let min_lrs = min_lrs.into();
        ensure!(
            !last_lrs.is_empty() && last_lrs.len() == min_lrs.len(),
            "initial and minimum rates must describe the same nonempty group list"
        );
        ensure!(
            last_lrs
                .iter()
                .zip(&min_lrs)
                .all(|(&lr, &min)| { nonnegative(lr) && nonnegative(min) && min <= lr }),
            "minimum and initial learning rates must be finite and satisfy 0 <= min <= initial"
        );
        ensure!(
            (0.0..1.0).contains(&config.factor),
            "factor must be in [0, 1)"
        );
        ensure!(
            nonnegative(config.eps),
            "epsilon must be finite and non-negative"
        );
        let (PlateauThreshold::Relative(threshold) | PlateauThreshold::Absolute(threshold)) =
            config.threshold;
        ensure!(
            nonnegative(threshold),
            "threshold must be finite and non-negative"
        );
        Ok(Self {
            config,
            last_lrs,
            min_lrs,
            best: None,
            bad_epochs: 0,
            cooldown_remaining: 0,
        })
    }

    pub fn last_lrs(&self) -> &[f64] {
        &self.last_lrs
    }

    /// Call after validation. Non-finite metrics count as non-improvements.
    pub fn step(&mut self, metric: f64) -> &[f64] {
        if metric.is_finite() && self.best.is_none_or(|best| self.is_better(metric, best)) {
            self.best = Some(metric);
            self.bad_epochs = 0;
        } else if self.cooldown_remaining == 0 {
            if self.bad_epochs == self.config.patience {
                for (lr, &min_lr) in self.last_lrs.iter_mut().zip(&self.min_lrs) {
                    let next = (*lr * self.config.factor).max(min_lr);
                    if *lr - next > self.config.eps {
                        *lr = next;
                    }
                }
                self.bad_epochs = 0;
                self.cooldown_remaining = self.config.cooldown;
                return &self.last_lrs;
            }
            self.bad_epochs += 1;
        }
        self.cooldown_remaining = self.cooldown_remaining.saturating_sub(1);
        &self.last_lrs
    }

    /// Writes the current rates to the corresponding existing optimizer groups.
    pub fn apply(&self, optimizer: &mut (impl Optimizer + ?Sized)) -> Result<()> {
        apply_group_lrs(optimizer, self.last_lrs())
    }

    fn is_better(&self, metric: f64, best: f64) -> bool {
        match (self.config.mode, self.config.threshold) {
            (PlateauMode::Min, PlateauThreshold::Relative(t)) => metric < best * (1.0 - t),
            (PlateauMode::Max, PlateauThreshold::Relative(t)) => metric > best * (1.0 + t),
            (PlateauMode::Min, PlateauThreshold::Absolute(t)) => metric < best - t,
            (PlateauMode::Max, PlateauThreshold::Absolute(t)) => metric > best + t,
        }
    }
}

impl SchedulerState for ReduceLrOnPlateau {
    type State = ReduceLrOnPlateauState;

    fn state_dict(&self) -> Result<Self::State> {
        Ok(ReduceLrOnPlateauState {
            config: self.config,
            last_lrs: self.last_lrs.clone(),
            min_lrs: self.min_lrs.clone(),
            best: self.best,
            bad_epochs: self.bad_epochs,
            cooldown_remaining: self.cooldown_remaining,
        })
    }

    fn load_state_dict(&mut self, state: &Self::State) -> Result<()> {
        ensure!(
            state.last_lrs.len() == self.last_lrs.len(),
            "scheduler parameter group count mismatch"
        );
        let mut restored = Self::new(state.config, state.last_lrs.clone(), state.min_lrs.clone())?;
        ensure!(
            state.best.is_none_or(f64::is_finite),
            "best metric must be finite"
        );
        ensure!(
            state.bad_epochs <= state.config.patience,
            "invalid bad epoch count"
        );
        ensure!(
            state.cooldown_remaining <= state.config.cooldown
                && (state.cooldown_remaining == 0 || state.bad_epochs == 0),
            "invalid cooldown state"
        );
        restored.best = state.best;
        restored.bad_epochs = state.bad_epochs;
        restored.cooldown_remaining = state.cooldown_remaining;
        *self = restored;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::torch::optim::muon::{Muon, MuonConfig};
    use crate::torch::optim::sam::{Sam, SamConfig};
    use tch::{Device, Kind, Tensor};

    #[test]
    fn schedulers_apply_rates_directly_to_sam_with_muon() -> Result<()> {
        let weights = Tensor::f_ones([2, 3], (Kind::Float, Device::Cpu))?.set_requires_grad(true);
        let mut optimizer = Sam::new(
            Muon::new([weights], MuonConfig::default())?,
            SamConfig::default(),
        )?;
        let mut scheduler = LrScheduler::new(Schedule::Exponential { gamma: 0.5 }, [0.02])?;
        scheduler.step();
        scheduler.apply(&mut optimizer)?;
        assert_rates(&[optimizer.state_dict()?.base_optimizer.config.lr], &[0.01]);

        let plateau = ReduceLrOnPlateau::new(PlateauConfig::default(), [0.03], [0.0])?;
        plateau.apply(&mut optimizer)?;
        assert!(optimizer.set_lr_group(1, 0.02).is_err());
        assert_rates(&[optimizer.state_dict()?.base_optimizer.config.lr], &[0.03]);
        Ok(())
    }

    #[test]
    fn cosine_restores_step_and_recomputes_group_rates() -> Result<()> {
        let mut original = LrScheduler::new(
            Schedule::CosineAnnealing {
                steps: 8,
                min_lr: 0.01,
            },
            [0.1, 0.2],
        )?;
        original.set_step(3);
        let mut restored = LrScheduler::new(Schedule::Exponential { gamma: 0.9 }, [0.3, 0.4])?;
        let mut state = original.state_dict()?;
        restored.load_state_dict(&state)?;
        assert_eq!(restored.step_index(), 3);
        assert_eq!(restored.last_lrs(), original.last_lrs());

        state.base_lrs.pop();
        assert!(restored.load_state_dict(&state).is_err());
        assert_eq!(restored.step(), original.step());
        Ok(())
    }

    #[test]
    fn plateau_restores_cooldown_and_metric_history() -> Result<()> {
        let config = PlateauConfig {
            patience: 1,
            cooldown: 2,
            ..Default::default()
        };
        let mut original = ReduceLrOnPlateau::new(config, [1.0], [0.0])?;
        for metric in [1.0, 2.0, 2.0] {
            original.step(metric);
        }
        let mut restored = ReduceLrOnPlateau::new(PlateauConfig::default(), [1.0], [0.0])?;
        let state = original.state_dict()?;
        assert_eq!(state.cooldown_remaining, 2);
        restored.load_state_dict(&state)?;
        let mut invalid = state;
        invalid.best = Some(f64::NAN);
        assert!(restored.load_state_dict(&invalid).is_err());

        for metric in [2.0, 2.0, 2.0, 2.0] {
            assert_eq!(restored.step(metric), original.step(metric));
        }
        assert_rates(restored.last_lrs(), &[0.01]);
        Ok(())
    }

    fn assert_rates(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
        }
    }

    #[test]
    fn multistep_counts_duplicate_milestones_for_each_group() -> Result<()> {
        let mut scheduler = LrScheduler::new(
            Schedule::MultiStep {
                milestones: vec![2, 2, 4],
                gamma: 0.5,
            },
            [1.0, 0.2],
        )?;
        assert_rates(scheduler.last_lrs(), &[1.0, 0.2]);
        assert_rates(scheduler.set_step(2), &[0.25, 0.05]);
        assert_rates(scheduler.set_step(4), &[0.125, 0.025]);
        Ok(())
    }

    #[test]
    fn cosine_restarts_at_growing_cycle_boundaries() -> Result<()> {
        let mut scheduler = LrScheduler::new(
            Schedule::CosineWarmRestarts {
                first_cycle_steps: 2,
                cycle_mult: 2,
                min_lr: 0.2,
            },
            [1.0],
        )?;
        assert_rates(scheduler.step(), &[0.6]);
        assert_rates(scheduler.step(), &[1.0]);
        assert_rates(scheduler.set_step(4), &[0.6]);
        assert_rates(scheduler.set_step(6), &[1.0]);
        Ok(())
    }

    #[test]
    fn warmup_stable_decay_reaches_and_holds_its_floor() -> Result<()> {
        let mut scheduler = LrScheduler::new(
            Schedule::WarmupStableDecay {
                warmup_steps: 2,
                stable_steps: 1,
                decay_steps: 2,
                min_lr_ratio: 0.2,
                cooldown: Cooldown::Linear,
            },
            [1.0],
        )?;
        for (step, expected) in [0.0, 0.5, 1.0, 1.0, 0.6, 0.2, 0.2].into_iter().enumerate() {
            assert_rates(scheduler.set_step(step as u64), &[expected]);
        }
        Ok(())
    }

    #[test]
    fn plateau_respects_patience_cooldown_and_per_group_floors() -> Result<()> {
        let mut scheduler = ReduceLrOnPlateau::new(
            PlateauConfig {
                patience: 1,
                cooldown: 1,
                factor: 0.5,
                ..Default::default()
            },
            [1.0, 0.2],
            [0.4, 0.1],
        )?;
        assert_rates(scheduler.step(1.0), &[1.0, 0.2]);
        assert_rates(scheduler.step(1.1), &[1.0, 0.2]);
        assert_rates(scheduler.step(1.1), &[0.5, 0.1]);
        assert_rates(scheduler.step(1.1), &[0.5, 0.1]);
        assert_rates(scheduler.step(1.1), &[0.5, 0.1]);
        assert_rates(scheduler.step(1.1), &[0.4, 0.1]);
        Ok(())
    }
}
