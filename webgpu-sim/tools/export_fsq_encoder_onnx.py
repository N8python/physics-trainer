#!/usr/bin/env python3
"""Export a verified ONNX/WASM encoder used only as a browser benchmark baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EncoderWrapper(torch.nn.Module):
    def __init__(self, autoencoder: torch.nn.Module) -> None:
        super().__init__()
        self.encoder = autoencoder.encoder
        self.quantizer = autoencoder.quantizer

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        _quantized, indices = self.quantizer(self.encoder(images))
        return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved = checkpoint["model_config"]
    config = FSQAutoencoderConfig(
        image_size=int(saved["image_size"]),
        latent_size=int(saved["latent_size"]),
        base_channels=int(saved["base_channels"]),
        channel_multipliers=tuple(saved["channel_multipliers"]),
        num_res_blocks=int(saved["num_res_blocks"]),
        levels=tuple(saved["levels"]),
    )
    autoencoder = FSQAutoencoder(config).eval()
    autoencoder.load_state_dict(checkpoint["model"], strict=True)
    wrapper = EncoderWrapper(autoencoder).eval()
    example = torch.zeros(1, 3, config.image_size, config.image_size)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Exporting FSQ encoder ONNX baseline...", flush=True)
    torch.onnx.export(
        wrapper,
        (example,),
        output,
        input_names=["images"],
        output_names=["indices"],
        dynamic_axes={"images": {0: "batch"}, "indices": {0: "batch"}},
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
    )
    model = onnx.load(output)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20_260_719)
    images = rng.uniform(0.0, 1.0, size=(1, 3, 256, 256)).astype(np.float32)
    with torch.inference_mode():
        expected = wrapper(torch.from_numpy(images)).numpy()
    actual = session.run(["indices"], {"images": images})[0]
    if not np.array_equal(actual, expected):
        raise RuntimeError(f"encoder ONNX parity failed at {np.count_nonzero(actual != expected)}/64 tokens")
    result = {
        "path": output.name,
        "bytes": output.stat().st_size,
        "sha256": sha256(output),
        "parameter_count": sum(parameter.numel() for parameter in wrapper.parameters()),
        "onnx_cpu_exact_tokens": 64,
    }
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
