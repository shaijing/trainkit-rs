//! Autograd operations that return gradients without accumulating into leaf tensors.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;

use anyhow::{Result, bail, ensure};
use tch::Tensor;

unsafe extern "C" {
    fn trainkit_autograd_grad(
        outputs: *const *const c_void,
        output_count: usize,
        inputs: *const *const c_void,
        input_count: usize,
        grad_outputs: *const *const c_void,
        grad_output_count: usize,
        has_retain_graph: bool,
        retain_graph: bool,
        create_graph: bool,
        allow_unused: bool,
        out: *const *mut c_void,
    ) -> *const c_char;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GradOptions {
    /// Retains the original graph. Defaults to the value of `create_graph`.
    pub retain_graph: Option<bool>,
    /// Records derivative operations for higher-order differentiation.
    pub create_graph: bool,
    /// Returns `None` for inputs disconnected from the outputs.
    pub allow_unused: bool,
}

/// Computes a vector–Jacobian product, returning one result per input.
///
/// Supply a cotangent for each non-scalar output. Use `None` for an output
/// that accepts an implicit gradient, or an empty slice when all do. Inputs
/// must require gradients, including disconnected inputs with `allow_unused`.
pub fn grad(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    grad_outputs: &[Option<&Tensor>],
    options: GradOptions,
) -> Result<Vec<Option<Tensor>>> {
    ensure!(
        !outputs.is_empty(),
        "autograd grad requires at least one output"
    );
    ensure!(
        !inputs.is_empty(),
        "autograd grad requires at least one input"
    );
    ensure!(
        grad_outputs.is_empty() || grad_outputs.len() == outputs.len(),
        "grad_outputs must be empty or contain one entry per output"
    );
    ensure!(
        outputs.iter().chain(inputs).all(|t| t.defined()),
        "autograd grad requires defined inputs and outputs"
    );

    let handles = |tensors: &[&Tensor]| -> Vec<*const c_void> {
        tensors.iter().map(|t| t.as_ptr().cast()).collect()
    };
    let outputs = handles(outputs);
    let inputs = handles(inputs);
    let grad_outputs: Vec<*const c_void> = grad_outputs
        .iter()
        .map(|t| t.map_or(ptr::null(), |t| t.as_ptr().cast()))
        .collect();
    let mut gradients: Vec<_> = inputs.iter().map(|_| Tensor::new()).collect();
    let handles: Vec<*mut c_void> = gradients
        .iter_mut()
        .map(|t| t.as_mut_ptr().cast())
        .collect();
    let error = unsafe {
        trainkit_autograd_grad(
            outputs.as_ptr(),
            outputs.len(),
            inputs.as_ptr(),
            inputs.len(),
            grad_outputs.as_ptr(),
            grad_outputs.len(),
            options.retain_graph.is_some(),
            options.retain_graph.unwrap_or_default(),
            options.create_graph,
            options.allow_unused,
            handles.as_ptr(),
        )
    };
    if !error.is_null() {
        bail!(
            "LibTorch autograd: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(gradients
        .into_iter()
        .map(|t| t.defined().then_some(t))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind};

    #[test]
    fn explicit_cotangents_support_unused_inputs_and_higher_derivatives() -> Result<()> {
        let x = Tensor::f_from_slice(&[2.0f64, 3.0])?.set_requires_grad(true);
        let unused = Tensor::f_ones([], (Kind::Double, Device::Cpu))?.set_requires_grad(true);
        let y = x.f_square()?;
        let scalar = x.f_sum(Kind::Double)?;
        let weights = Tensor::f_from_slice(&[4.0f64, 5.0])?;
        let outputs = [&y, &scalar];
        let inputs = [&x, &unused];
        let cotangents = [Some(&weights), None];
        assert!(
            grad(
                &outputs,
                &inputs,
                &cotangents,
                GradOptions {
                    retain_graph: Some(true),
                    ..Default::default()
                },
            )
            .is_err()
        );

        let first = grad(
            &outputs,
            &inputs,
            &cotangents,
            GradOptions {
                create_graph: true,
                allow_unused: true,
                ..Default::default()
            },
        )?;
        assert!(first[1].is_none());
        let first = first[0].as_ref().unwrap();
        assert!(first.f_equal(&Tensor::f_from_slice(&[17.0f64, 31.0])?)?);
        let summed = first.f_sum(Kind::Double)?;
        let second = grad(&[&summed], &[&x], &[], GradOptions::default())?;
        assert!(
            second[0]
                .as_ref()
                .unwrap()
                .f_equal(&Tensor::f_from_slice(&[8.0f64, 10.0])?)?
        );
        assert!(!x.f_grad()?.defined());
        Ok(())
    }
}
