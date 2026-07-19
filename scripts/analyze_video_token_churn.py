#!/usr/bin/env python3
"""Measure FSQ token changes between consecutive frames of a PNG sequence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def load_model(path: Path) -> tuple[FSQAutoencoder, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint["model_config"]
    config = FSQAutoencoderConfig(
        image_size=int(saved["image_size"]),
        latent_size=int(saved["latent_size"]),
        base_channels=int(saved["base_channels"]),
        channel_multipliers=tuple(saved["channel_multipliers"]),
        num_res_blocks=int(saved["num_res_blocks"]),
        levels=tuple(saved["levels"]),
    )
    model = FSQAutoencoder(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.cuda().to(memory_format=torch.channels_last).eval(), checkpoint


def summary(values: torch.Tensor) -> dict[str, float | int]:
    floating = values.float()
    return {
        "mean": float(floating.mean()),
        "median": float(floating.median()),
        "minimum": int(values.min()),
        "maximum": int(values.max()),
        "standard_deviation": float(floating.std(unbiased=False)),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    frame_paths = sorted(args.frames.expanduser().resolve().glob("frame_*.png"))
    if len(frame_paths) < 2:
        raise ValueError("at least two frame_*.png images are required")
    arrays = []
    for path in frame_paths:
        with Image.open(path) as image:
            arrays.append(np.array(image.convert("RGB"), dtype=np.uint8, copy=True))
    frames = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)

    checkpoint_path = args.checkpoint.expanduser().resolve()
    model, checkpoint = load_model(checkpoint_path)
    encoded_batches = []
    with torch.inference_mode():
        for start in range(0, len(frames), args.batch_size):
            stop = min(start + args.batch_size, len(frames))
            batch = frames[start:stop].cuda(non_blocking=True).to(dtype=torch.float32).div_(255.0)
            batch = batch.to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _quantized, indices, _raw = model.encode(batch)
            encoded_batches.append(indices.cpu())
            print(f"Encoded frames {start}-{stop - 1}", flush=True)

    indices = torch.cat(encoded_batches)
    token_changes = (indices[1:] != indices[:-1]).flatten(1).sum(dim=1)
    basis = model.quantizer.basis.cpu()
    levels = model.quantizer.levels.long().cpu()
    digits = (indices[..., None] // basis) % levels
    scalar_changes = (digits[1:] != digits[:-1]).flatten(1).sum(dim=1)
    changed_dimensions_per_token = (digits[1:] != digits[:-1]).sum(dim=-1)
    total_tokens = int(indices[0].numel())
    total_scalars = int(digits[0].numel())
    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "frames_directory": str(args.frames.expanduser().resolve()),
        "frame_count": len(frame_paths),
        "transition_count": len(frame_paths) - 1,
        "tokens_per_frame": total_tokens,
        "scalar_values_per_frame": total_scalars,
        "token_changes_per_transition": token_changes.tolist(),
        "token_changes": summary(token_changes),
        "mean_token_change_fraction": float(token_changes.float().mean() / total_tokens),
        "mean_token_retention_fraction": float(1.0 - token_changes.float().mean() / total_tokens),
        "scalar_changes_per_transition": scalar_changes.tolist(),
        "scalar_changes": summary(scalar_changes),
        "mean_scalar_change_fraction": float(scalar_changes.float().mean() / total_scalars),
        "changed_scalar_dimensions_per_changed_token": float(
            changed_dimensions_per_token.sum() / token_changes.sum().clamp_min(1)
        ),
    }
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
