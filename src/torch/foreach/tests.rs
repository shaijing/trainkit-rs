use super::*;
use tch::{Device, Kind};

#[test]
fn foreach_binary_ops_match_tensor_ops() -> Result<()> {
    check_ops(Device::Cpu)?;
    if tch::Cuda::is_available() {
        check_ops(Device::Cuda(0))?;
    }
    Ok(())
}

fn check_ops(device: Device) -> Result<()> {
    let tensor = |value| Tensor::f_full([8], value, (Kind::Float, device));
    let lhs = [tensor(8.0)?, tensor(12.0)?];
    let rhs = [tensor(2.0)?, tensor(3.0)?];
    let sum = add(&lhs, &rhs, 0.5)?;
    let product = mul(&lhs, &rhs)?;
    let quotient = div(&lhs, &rhs)?;
    for i in 0..lhs.len() {
        assert!(sum[i].f_equal(&lhs[i].f_add(&rhs[i].f_mul_scalar(0.5)?)?)?);
        assert!(product[i].f_equal(&lhs[i].f_mul(&rhs[i])?)?);
        assert!(quotient[i].f_equal(&tensor(4.0)?)?);
    }

    let mut inplace = mul_scalar(&lhs, 2.0)?;
    div_scalar_(&mut inplace, 2.0)?;
    add_(&mut inplace, &rhs, 0.5)?;
    for (actual, expected) in inplace.iter().zip(&sum) {
        assert!(actual.f_equal(expected)?);
    }

    assert!(div(&lhs, &rhs[..1]).is_err());
    assert!(add(&[], &[], 1.0)?.is_empty());
    Ok(())
}

#[test]
fn foreach_operation_families_dispatch_to_aten() -> Result<()> {
    let tensor = |value| Tensor::f_full([2, 2], value, (Kind::Float, Device::Cpu));
    let lhs = [tensor(4.0)?];
    let rhs = [tensor(2.0)?];
    let weights = [tensor(0.5)?];

    assert!(arithmetic::sqrt(&lhs)?[0].f_equal(&rhs[0])?);
    assert!(arithmetic::sub_scalars(&lhs, &[2.0])?[0].f_equal(&rhs[0])?);
    assert!(arithmetic::lerp(&lhs, &rhs, &weights)?[0].f_equal(&tensor(3.0)?)?);
    assert!(arithmetic::addcdiv_scalars(&lhs, &rhs, &rhs, &[2.0])?[0].f_equal(&tensor(6.0)?)?);
    assert!(arithmetic::pow_base(2.0, &rhs)?[0].f_equal(&lhs[0])?);
    assert!(comparison::clamp_max(&lhs, &rhs)?[0].f_equal(&rhs[0])?);
    assert!(special::cos(&lhs)?[0].f_equal(&lhs[0].f_cos()?)?);

    let norm = reduction::norm(&lhs, 2.0, Some(Kind::Double))?;
    assert_eq!(norm[0].kind(), Kind::Double);
    assert_eq!(norm[0].f_double_value(&[])?, 8.0);
    assert_eq!(
        reduction::powsum(&lhs, 2.0, None)?[0].f_double_value(&[])?,
        64.0
    );
    assert_eq!(reduction::max(&lhs)?[0].f_double_value(&[])?, 4.0);
    assert!(super::tensor::mm(&lhs, &rhs)?[0].f_equal(&tensor(16.0)?)?);

    let mut cloned = super::tensor::clone(&lhs, Some(MemoryFormat::Contiguous))?;
    super::tensor::copy_(&mut cloned, &rhs, false)?;
    assert!(cloned[0].f_equal(&rhs[0])?);
    zero_(&mut cloned)?;
    assert!(cloned[0].f_equal(&tensor(0.0)?)?);
    assert!(lhs[0].f_equal(&tensor(4.0)?)?);
    assert!(lerp_scalars(&lhs, &rhs, &[]).is_err());
    Ok(())
}
