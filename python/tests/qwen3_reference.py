"""Create a small dense Qwen3 fixture or reference the official local snapshot."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    if args.snapshot:
        tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.snapshot, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Who are you?"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        (args.output / "prompt.txt").write_text(prompt, encoding="utf-8")
        batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = batch.input_ids.to(model.device)
        mask = batch.attention_mask.to(model.device)
    else:
        torch.manual_seed(23)
        cfg = Qwen3Config(
            vocab_size=37, hidden_size=24, intermediate_size=40, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=32, pad_token_id=0, bos_token_id=1,
            eos_token_id=None, tie_word_embeddings=False, attention_bias=True,
            use_sliding_window=True, sliding_window=3,
            layer_types=["full_attention", "sliding_attention"],
            rope_parameters={"rope_type": "linear", "rope_theta": 1000000.0, "factor": 2.0},
        )
        model = Qwen3ForCausalLM(cfg).eval()
        model.save_pretrained(args.output)
        ids = torch.tensor([[1, 8, 9, 3, 4], [0, 0, 2, 5, 7]])
        mask = ids.ne(0).long()

    with torch.no_grad():
        result = model(
            input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True,
        )
        generated = model.generate(
            ids, attention_mask=mask, max_new_tokens=3, do_sample=False,
        )
    save_file(
        {
            "input_ids": ids.cpu(),
            "attention_mask": mask.cpu(),
            "last_hidden_state": result.hidden_states[-1].cpu().contiguous(),
            "logits": result.logits.cpu().contiguous(),
            "generated": generated.cpu().contiguous(),
        },
        args.output / "reference.safetensors",
    )


if __name__ == "__main__":
    main()
