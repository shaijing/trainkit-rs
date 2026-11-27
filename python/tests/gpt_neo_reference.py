"""Save a small GPT-Neo snapshot and Python Transformers reference outputs."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPTNeoConfig, GPTNeoForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.manual_seed(46)
    cfg = GPTNeoConfig(
        vocab_size=31,
        hidden_size=16,
        num_heads=4,
        num_layers=2,
        intermediate_size=28,
        attention_types=[[["global", "local"], 1]],
        window_size=2,
        max_position_embeddings=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
    )
    model = GPTNeoForCausalLM(cfg).eval()
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output)
    ids = torch.tensor([[1, 8, 9, 3, 4], [0, 0, 2, 5, 7]])
    mask = ids.ne(0).long()
    types = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 1, 1]])
    labels = ids.masked_fill(mask.eq(0), -100)
    with torch.no_grad():
        result = model(
            input_ids=ids,
            attention_mask=mask,
            token_type_ids=types,
            labels=labels,
            use_cache=False,
            output_hidden_states=True,
        )
        generated = model.generate(
            ids, attention_mask=mask, max_new_tokens=3, do_sample=False,
        )
    save_file(
        {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": types,
            "labels": labels,
            "last_hidden_state": result.hidden_states[-1].contiguous(),
            "logits": result.logits.contiguous(),
            "loss": result.loss,
            "generated": generated,
        },
        args.output / "reference.safetensors",
    )


if __name__ == "__main__":
    main()
