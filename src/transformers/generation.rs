//! Batched autoregressive decoding with a dynamic key/value cache.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor, no_grad_guard};

use super::models::auto::{CausalLanguageModel, ModelInputs};

/// Key and value tensors for one layer, using [batch, sequence, heads, head_dim].
#[derive(Debug)]
pub struct LayerKv {
    pub key: Tensor,
    pub value: Tensor,
}

#[derive(Debug)]
pub struct KvCache {
    pub layers: Vec<LayerKv>,
}

impl KvCache {
    pub fn sequence_length(&self) -> Result<i64> {
        let first = self
            .layers
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty KV cache"))?;
        let (_, length, _, _) = first.key.size4()?;
        Ok(length)
    }
}

#[derive(Debug)]
pub struct CachedCausalLmOutput {
    pub logits: Tensor,
    pub cache: KvCache,
}

#[derive(Debug, Clone, Copy)]
pub struct GenerationOptions {
    pub max_new_tokens: usize,
    pub eos_token_id: Option<i64>,
    pub pad_token_id: Option<i64>,
    /// `None` selects greedy decoding.
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 20,
            eos_token_id: None,
            pad_token_id: None,
            temperature: None,
            top_k: None,
        }
    }
}

/// Generates token IDs including the prompt. Batched prompts with a mask must
/// be left padded so their final position is a visible token.
pub fn generate(
    model: &dyn CausalLanguageModel,
    input_ids: &Tensor,
    attention_mask: Option<&Tensor>,
    options: GenerationOptions,
) -> Result<Tensor> {
    let _guard = no_grad_guard();
    let (batch, prompt) = input_ids.size2()?;
    let device = input_ids.device();
    ensure!(
        batch > 0 && prompt > 0 && input_ids.f_kind()? == Kind::Int64,
        "expected nonempty int64 prompts"
    );
    ensure!(
        options
            .temperature
            .is_none_or(|value| value.is_finite() && value > 0.0),
        "invalid sampling temperature"
    );
    ensure!(
        options.top_k.is_none_or(|k| k > 0)
            && (options.top_k.is_none() || options.temperature.is_some()),
        "top_k requires a positive sampling temperature"
    );
    let mut mask = attention_mask
        .map(|mask| -> Result<Tensor> {
            ensure!(
                mask.size() == [batch, prompt] && mask.device() == device,
                "invalid generation attention mask"
            );
            let mask = mask.f_ne(0)?;
            ensure!(
                mask.f_select(1, prompt - 1)?.f_all()?.f_int64_value(&[])? != 0,
                "generation requires left-padded prompts"
            );
            Ok(mask)
        })
        .transpose()?;
    if options.max_new_tokens == 0 {
        return Ok(input_ids.shallow_clone());
    }

    let mut generated = vec![input_ids.shallow_clone()];
    let mut token = input_ids.shallow_clone();
    let mut cache = None;
    let mut finished = Tensor::f_zeros([batch], (Kind::Bool, device))?;
    for _ in 0..options.max_new_tokens {
        let positions = mask
            .as_ref()
            .map(|mask| -> Result<_> {
                let positions = mask
                    .f_cumsum(1, Kind::Int64)?
                    .f_sub_scalar(1)?
                    .f_clamp_min(0)?;
                let count = token.size2()?.1;
                Ok(positions.f_narrow(1, positions.size2()?.1 - count, count)?)
            })
            .transpose()?;
        let output = model.forward_cached(
            &token,
            ModelInputs {
                attention_mask: mask.as_ref(),
                position_ids: positions.as_ref(),
                token_type_ids: None,
            },
            cache.as_ref(),
        )?;
        cache = Some(output.cache);
        let scores = output.logits.f_select(1, output.logits.size3()?.1 - 1)?;
        let vocab = scores.size2()?.1;
        ensure!(
            [options.eos_token_id, options.pad_token_id]
                .into_iter()
                .flatten()
                .all(|id| (0..vocab).contains(&id)),
            "generation special token ID outside vocabulary"
        );
        let mut next = if let Some(temperature) = options.temperature {
            let scores = scores.f_to_kind(Kind::Float)?.f_div_scalar(temperature)?;
            if let Some(top_k) = options.top_k {
                let (values, indices) =
                    scores.f_topk(i64::try_from(top_k)?.min(vocab), -1, true, false)?;
                indices.f_gather(
                    1,
                    &values.f_softmax(-1, None)?.f_multinomial(1, false)?,
                    false,
                )?
            } else {
                scores.f_softmax(-1, None)?.f_multinomial(1, false)?
            }
        } else {
            scores.f_argmax(-1, true)?
        };
        if let Some(eos) = options.eos_token_id {
            next = next.f_masked_fill(
                &finished.f_unsqueeze(1)?,
                options.pad_token_id.unwrap_or(eos),
            )?;
            finished = finished.f_logical_or(&next.f_squeeze_dim(1)?.f_eq(eos)?)?;
        }
        generated.push(next.shallow_clone());
        token = next;
        if options.eos_token_id.is_some() && finished.f_all()?.f_int64_value(&[])? != 0 {
            break;
        }
        if let Some(mask) = &mut mask {
            *mask = Tensor::f_cat(
                &[&*mask, &Tensor::f_ones([batch, 1], (Kind::Bool, device))?],
                1,
            )?;
        }
    }
    Ok(Tensor::f_cat(&generated, 1)?)
}
