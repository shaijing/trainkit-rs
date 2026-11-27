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

#[test]
fn foreach_out_writes_into_caller_storage() -> Result<()> {
    check_out(Device::Cpu)?;
    if tch::Cuda::is_available() {
        check_out(Device::Cuda(0))?;
    }
    Ok(())
}

fn check_out(device: Device) -> Result<()> {
    let lhs = [Tensor::from_slice(&[3.0_f32, 4.0]).to_device(device)];
    let mut output = [Tensor::zeros_like(&lhs[0])];
    let alias = output[0].shallow_clone();

    add_scalar_out(&lhs, 2.0, &mut output)?;
    assert!(alias.f_equal(&Tensor::from_slice(&[5.0_f32, 6.0]).to_device(device))?);
    assert!(lhs[0].f_equal(&Tensor::from_slice(&[3.0_f32, 4.0]).to_device(device))?);
    assert!(sqrt_out(&lhs, &mut []).is_err());
    zero_out(&lhs, &mut output)?;
    assert!(alias.f_equal(&Tensor::zeros_like(&lhs[0]))?);

    let mut norms = [Tensor::zeros([], (Kind::Double, device))];
    norm_out(&lhs, 2.0, Some(Kind::Double), &mut norms)?;
    assert_eq!(norms[0].f_double_value(&[])?, 5.0);

    let scalar_tensor = Tensor::f_full([], 2.0, (Kind::Float, device))?;
    add_tensor_typed_out(&lhs, &scalar_tensor, Scalar::Int(3), &mut output)?;
    assert!(alias.f_equal(&lhs[0].f_add_scalar(6.0)?)?);
    mul_tensor_out(&lhs, &scalar_tensor, &mut output)?;
    assert!(alias.f_equal(&lhs[0].f_mul_scalar(2.0)?)?);
    div_tensor_out(&lhs, &scalar_tensor, &mut output)?;
    assert!(alias.f_equal(&lhs[0].f_div_scalar(2.0)?)?);

    let packed = Tensor::f_from_slice(&[2.0_f32])?;
    addcmul_tensor_out(&lhs, &lhs, &lhs, &packed, &mut output)?;
    let expected = lhs[0].f_add(&lhs[0].f_square()?.f_mul_scalar(2.0)?)?;
    assert!(alias.f_equal(&expected)?);
    addcdiv_tensor_out(&lhs, &lhs, &lhs, &packed, &mut output)?;
    assert!(alias.f_equal(&lhs[0].f_add_scalar(2.0)?)?);
    let empty_coefficients = Tensor::f_empty([0], (Kind::Float, Device::Cpu))?;
    assert!(addcdiv_tensor_out(&lhs, &lhs, &lhs, &empty_coefficients, &mut output).is_err());
    Ok(())
}

#[test]
fn foreach_typed_scalars_preserve_scalar_kinds() -> Result<()> {
    let lhs = [Tensor::from_slice(&[1_i64])];
    let precise = (1_i64 << 53) + 1;
    let result = add_scalar_typed(&lhs, Scalar::Int(precise))?;
    assert_eq!(result[0].kind(), Kind::Int64);
    assert_eq!(result[0].f_int64_value(&[0])?, precise + 1);
    assert_eq!(add_scalar(&lhs, 2.0)?[0].kind(), Kind::Float);

    let mixed_lhs = [lhs[0].shallow_clone(), lhs[0].shallow_clone()];
    let mixed = add_scalars_typed(&mixed_lhs, &[Scalar::Int(2), Scalar::Float(2.5)])?;
    assert_eq!(mixed[0].kind(), Kind::Int64);
    assert_eq!(mixed[0].f_int64_value(&[0])?, 3);
    assert_eq!(mixed[1].f_double_value(&[0])?, 3.5);

    let complex = add_scalar_typed(
        &lhs,
        Scalar::Complex {
            real: 2.0,
            imag: 3.0,
        },
    )?;
    assert_eq!(complex[0].f_imag()?.f_double_value(&[0])?, 3.0);
    let mut output = [Tensor::zeros_like(&lhs[0])];
    add_scalar_typed_out(&lhs, Scalar::Int(precise), &mut output)?;
    assert_eq!(output[0].f_int64_value(&[0])?, precise + 1);
    Ok(())
}
