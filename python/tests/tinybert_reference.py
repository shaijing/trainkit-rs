"""Prepare a local TinyBERT SafeTensors snapshot and PyTorch reference outputs.

Pass the locally cached huawei-noah/TinyBERT_General_4L_312D snapshot and a
new output directory. The Rust test reads the resulting directory from
TRAINKIT_TINYBERT_SNAPSHOT.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    # The upstream checkpoint uses PyTorch's legacy .bin format.
    weights = torch.load(
        args.snapshot / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    model, loading = AutoModel.from_pretrained(
        args.snapshot,
        local_files_only=True,
        use_safetensors=False,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Incomplete reference backbone: {loading}")
    model.eval()

    input_ids = torch.tensor(
        [[101, 7592, 2088, 102, 0, 0], [101, 2023, 2003, 1037, 3231, 102]]
    )
    attention_mask = input_ids.ne(0).long()
    token_type_ids = torch.tensor([[0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1]])
    with torch.no_grad():
        reference = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

    args.output.mkdir(parents=True)
    (args.output / "config.json").write_bytes(
        (args.snapshot / "config.json").read_bytes()
    )
    save_file(
        {
            key: value.contiguous()
            for key, value in weights.items()
            if key.startswith("bert.")
        },
        args.output / "model.safetensors",
    )
    save_file(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "last_hidden_state": reference.last_hidden_state.contiguous(),
            "pooler_output": reference.pooler_output.contiguous(),
        },
        args.output / "reference.safetensors",
    )


if __name__ == "__main__":
    main()
