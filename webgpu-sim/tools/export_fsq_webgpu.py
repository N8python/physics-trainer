#!/usr/bin/env python3
"""Export the trained FSQ encoder and decoder for the handrolled WebGPU runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch


ALIGNMENT = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def align(payload: bytearray) -> None:
    padding = (-len(payload)) % ALIGNMENT
    if padding:
        payload.extend(b"\0" * padding)


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    payload = bytearray()
    tensors: dict[str, dict[str, object]] = {}
    parameter_count = 0
    for index, (name, value) in enumerate(sorted(checkpoint["model"].items()), start=1):
        if not (name.startswith("encoder.") or name.startswith("decoder.")):
            continue
        array = value.detach().float().contiguous().numpy().astype("<f4", copy=False)
        align(payload)
        offset = len(payload)
        raw = array.tobytes(order="C")
        payload.extend(raw)
        tensors[name] = {"shape": list(array.shape), "offset": offset, "bytes": len(raw)}
        parameter_count += array.size
        print(f"{index:03d} {name} {tuple(array.shape)}", flush=True)

    saved = checkpoint["model_config"]
    header = {
        "format": "tinyworld-fsq-codec-f32-v1",
        "alignment": ALIGNMENT,
        "checkpoint": {
            "epoch": int(checkpoint.get("epoch", -1)) + 1,
            "global_step": int(checkpoint.get("global_step", -1)),
            "sha256": sha256(checkpoint_path),
        },
        "config": {
            "image_size": int(saved["image_size"]),
            "latent_size": int(saved["latent_size"]),
            "base_channels": int(saved["base_channels"]),
            "channel_multipliers": list(saved["channel_multipliers"]),
            "num_res_blocks": int(saved["num_res_blocks"]),
            "levels": list(saved["levels"]),
            "group_norm_epsilon": 1e-6,
            "fsq_epsilon": 1e-3,
        },
        "parameter_count": int(parameter_count),
        "tensors": tensors,
    }
    encoded_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    output = output_dir / "fsq-codec-f32.bin"
    with output.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded_header)))
        handle.write(encoded_header)
        handle.write(payload)

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["codec"] = {
        "path": output.name,
        "bytes": output.stat().st_size,
        "sha256": sha256(output),
        "parameter_count": int(parameter_count),
        "checkpoint_epoch": header["checkpoint"]["epoch"],
        "checkpoint_global_step": header["checkpoint"]["global_step"],
        "config": header["config"],
        "format": header["format"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["codec"], indent=2), flush=True)


if __name__ == "__main__":
    main()
