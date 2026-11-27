//! Reference values from .venv PyTorch 2.13, with scalar optimizer paths.

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use super::adaptive::{AdaptiveOptimizer, Algorithm};
use super::checkpoint::{CheckpointState, read_checkpoint, save_checkpoint};
use super::lbfgs::{Lbfgs, LbfgsConfig, LineSearch};
use super::lr_scheduler::{LrScheduler, Schedule};
use super::*;

#[test]
fn per_parameter_optimizers_match_pytorch_and_resume() -> Result<()> {
    check_algorithms(Device::Cpu)?;
    if tch::Cuda::is_available() {
        check_algorithms(Device::Cuda(0))?;
    }
    Ok(())
}

fn check_algorithms(device: Device) -> Result<()> {
    check(
        adadelta::AdadeltaConfig {
            lr: 0.1,
            weight_decay: 0.02,
            ..Default::default()
        },
        [
            1.9964806264263242,
            -1.003535188616511,
            0.503533065940883,
            2.996472748971018,
        ],
        device,
        false,
    )?;
    check(
        adafactor::AdafactorConfig {
            lr: 0.1,
            ..Default::default()
        },
        [
            1.1544379757074537,
            -2.195805282582167,
            1.634440499306277,
            1.930439240117171,
        ],
        device,
        false,
    )?;
    check(
        adagrad::AdagradConfig {
            lr: 0.1,
            lr_decay: 0.05,
            initial_accumulator_value: 0.2,
            ..Default::default()
        },
        [
            1.8457719938979773,
            -0.8466324089786892,
            0.28608976545041426,
            2.763443814786632,
        ],
        device,
        true,
    )?;
    check(
        adamax::AdamaxConfig {
            lr: 0.1,
            weight_decay: 0.02,
            ..Default::default()
        },
        [
            1.5510570254815284,
            -1.4450079374932858,
            0.9455652785600003,
            2.5529545486104617,
        ],
        device,
        false,
    )?;
    check(
        asgd::AsgdConfig {
            lr: 0.1,
            weight_decay: 0.02,
            t0: 1.0,
            lambd: 0.02,
            ..Default::default()
        },
        [
            -0.622581353167943,
            -6.088194618084223,
            8.163685544776667,
            -7.33335732442011,
        ],
        device,
        false,
    )?;
    check(
        nadam::NAdamConfig {
            lr: 0.1,
            weight_decay: 0.02,
            decoupled_weight_decay: true,
            ..Default::default()
        },
        [
            1.352645318318885,
            -1.5996893424770258,
            1.107633566398348,
            2.336756869275172,
        ],
        device,
        false,
    )?;
    check(
        radam::RAdamConfig {
            lr: 0.1,
            weight_decay: 0.02,
            decoupled_weight_decay: true,
            ..Default::default()
        },
        [
            1.1702870175617182,
            -2.5737618452555058,
            2.8734202721052777,
            -0.22074403958699199,
        ],
        device,
        false,
    )?;
    check(
        rmsprop::RmspropConfig {
            lr: 0.1,
            weight_decay: 0.02,
            centered: true,
            momentum: 0.5,
            ..Default::default()
        },
        [
            -6.099538689008535,
            -9.129937917205401,
            8.640223222830558,
            -5.145432928411424,
        ],
        device,
        false,
    )?;
    check(
        rprop::RpropConfig {
            lr: 0.1,
            ..Default::default()
        },
        [1.148704, -1.851296, 1.351296, 2.148704],
        device,
        false,
    )?;
    check(
        sparse_adam::SparseAdamConfig {
            lr: 0.1,
            ..Default::default()
        },
        [
            1.7466882574950369,
            -0.7429896831147672,
            0.18713278330444108,
            2.681013597850622,
        ],
        device,
        true,
    )?;
    Ok(())
}

fn check<C: Algorithm>(config: C, expected: [f64; 4], device: Device, sparse: bool) -> Result<()> {
    let mut p = Tensor::f_from_slice(&[2.0, -1.0, 0.5, 3.0])?
        .f_reshape([2, 2])?
        .f_to_device(device)?
        .set_requires_grad(true);
    let mut optimizer = AdaptiveOptimizer::new([p.shallow_clone()], config)?;
    let coeff = Tensor::f_from_slice(&[1.0, 2.0, -3.0, 4.0])?
        .f_reshape([2, 2])?
        .f_to_device(device)?;
    for i in 0..8i64 {
        let sign = if i == 4 { -1.0 } else { 1.0 };
        optimizer.step(Some(&mut || {
            if sparse {
                let row = Tensor::f_from_slice(&[i % 2, i % 2])?.f_to_device(device)?;
                Ok(Tensor::f_embedding(&p, &row, -1, false, true)?
                    .f_square()?
                    .f_sum(Kind::Double)?
                    .f_mul_scalar(sign)?)
            } else {
                Ok(p.f_mul(&coeff)?
                    .f_sum(Kind::Double)?
                    .f_mul_scalar(sign * (i + 1) as f64)?)
            }
        }))?;
        if i == 3 {
            // Recreate both parameters and optimizer, round-trip the checkpoint
            // representation, and continue using the restored optimizer.
            let mut buffers = Vec::new();
            let metadata = optimizer.state_dict()?.into_parts(&mut buffers);
            let state = <AdaptiveOptimizer<C> as Optimizer>::State::from_parts(
                metadata,
                &mut buffers.into(),
            )?;
            p = p.f_detach()?.f_detach_copy()?.set_requires_grad(true);
            optimizer = AdaptiveOptimizer::new([p.shallow_clone()], config)?;
            optimizer.load_state_dict(&state)?;
        }
    }
    let expected = Tensor::f_from_slice(&expected)?
        .f_reshape([2, 2])?
        .f_to_device(device)?;
    ensure!(
        p.f_allclose(&expected, 1e-8, 1e-8, false)?,
        "{} {device:?} got {:?}",
        C::NAME,
        Vec::<f64>::try_from(p.f_reshape([-1])?.f_to_device(Device::Cpu)?)?
    );
    assert_eq!(
        optimizer.state_dict()?.groups[0].params[0]
            .as_ref()
            .unwrap()
            .step,
        8
    );
    Ok(())
}

#[test]
fn lbfgs_matches_pytorch_and_restores_history() -> Result<()> {
    for line_search in [None, Some(LineSearch::StrongWolfe)] {
        let config = LbfgsConfig {
            lr: 0.8,
            max_iter: 2,
            line_search,
            ..Default::default()
        };
        let mut p = Tensor::f_from_slice(&[3.0f64, -4.0])?.set_requires_grad(true);
        let mut optimizer = Lbfgs::new([p.shallow_clone()], config)?;
        let coeff = Tensor::f_from_slice(&[1.0, 3.0])?;
        for i in 0..5 {
            optimizer.step(Some(&mut || {
                Ok(p.f_sub_scalar(1.0)?
                    .f_square()?
                    .f_mul(&coeff)?
                    .f_sum(Kind::Double)?)
            }))?;
            if i == 1 {
                let scheduler = LrScheduler::new(
                    Schedule::Step {
                        step_size: 1,
                        gamma: 0.5,
                    },
                    [config.lr],
                )?;
                let file = tempfile::NamedTempFile::new()?;
                save_checkpoint(file.path(), &optimizer, &scheduler)?;
                let (state, _) = read_checkpoint::<Lbfgs, LrScheduler>(file.path())?;
                p = p.f_detach()?.f_detach_copy()?.set_requires_grad(true);
                optimizer = Lbfgs::new([p.shallow_clone()], config)?;
                optimizer.load_state_dict(&state)?;
            }
        }
        assert!(p.f_allclose(
            &Tensor::f_from_slice(&[1.1433322465610043, 1.043003293573405])?,
            1e-10,
            1e-10,
            false
        )?);
        assert_eq!(optimizer.state_dict()?.evaluations, 10);
    }
    Ok(())
}

#[test]
fn lbfgs_strong_wolfe_refines_overshoot_and_restores_failed_trials() -> Result<()> {
    let p = Tensor::f_from_slice(&[3.0f64])?.set_requires_grad(true);
    let config = LbfgsConfig {
        lr: 10.0,
        max_iter: 2,
        max_eval: Some(10),
        line_search: Some(LineSearch::StrongWolfe),
        ..Default::default()
    };
    let mut optimizer = Lbfgs::new([p.shallow_clone()], config)?;
    let mut calls = 0;
    let failed = optimizer.step(Some(&mut || {
        calls += 1;
        ensure!(calls == 1, "failed trial");
        Ok(p.f_sub_scalar(1.0)?.f_square()?.f_sum(Kind::Double)?)
    }));
    assert!(failed.is_err());
    assert_eq!(p.f_double_value(&[0])?, 3.0);
    assert_eq!(optimizer.state_dict()?.evaluations, 0);

    optimizer.step(Some(&mut || {
        Ok(p.f_sub_scalar(1.0)?.f_square()?.f_sum(Kind::Double)?)
    }))?;
    assert!((p.f_double_value(&[0])? - 1.0).abs() < 1e-10);
    assert!(optimizer.state_dict()?.evaluations >= 3);
    Ok(())
}
