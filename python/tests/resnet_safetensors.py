"""Export Python ResNet-18 weights and verify Rust reproduces its logits."""

import argparse
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from safetensors.torch import save_file
import torch


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT.parent / "icml2027-muonsam/src/research/models/resnet.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    if not args.reference.is_file():
        parser.error(f"ResNet reference file not found: {args.reference}")

    # Isolate the model file from the reference project's model registry.
    factory = ModuleType("research.models.factory")
    factory.register_model = lambda _name: lambda constructor: constructor
    with patch.dict(sys.modules, {factory.__name__: factory}):
        reference = runpy.run_path(str(args.reference))

    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = reference["resnet18_c"](num_classes=10).eval()
    inputs = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        logits = model(inputs)

    with TemporaryDirectory(prefix="trainkit-resnet-") as directory:
        directory = Path(directory)
        weights = directory / "model.safetensors"
        expected = directory / "expected.safetensors"
        save_file(model.state_dict(), weights)
        save_file({"inputs": inputs, "logits": logits}, expected)
        subprocess.run(
            [
                "just", "run-tch", "--locked", "--example", "resnet_safetensors",
                "--", str(weights), str(expected),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
