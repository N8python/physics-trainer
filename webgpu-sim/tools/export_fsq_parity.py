#!/usr/bin/env python3
"""Export deterministic FSQ encoder/decoder fixtures for browser parity tests."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-id", default="balls-3-sample-0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(project_root), str(project_root / "scripts"), str(project_root / "spark-gpt")]

    from evaluate_collision_ppl import load_autoencoder
    from physics_online import OnlinePhysicsVideoDataset, PhysicsVideoConfig

    prompt_bank = json.loads(args.prompts.read_text(encoding="utf-8"))
    prompt = next(item for item in prompt_bank["prompts"] if item["id"] == args.prompt_id)
    dataset = OnlinePhysicsVideoDataset(
        steps=1,
        documents_per_batch=1,
        rank=0,
        world_size=1,
        seed=int(prompt["seed"]),
        config=PhysicsVideoConfig(empty_probability=0.0),
    )
    rng = random.Random(int(prompt["seed"]))
    _space, bodies, color_indices = dataset._make_space(rng, int(prompt["count"]))
    positions = [(float(body.position.x), float(body.position.y)) for body in bodies]
    frame = dataset.renderer.render(positions, color_indices, y_up=True)

    model = load_autoencoder(args.checkpoint, torch.device("cpu"))
    image = frame.unsqueeze(0).float().mul_(1.0 / 255.0)
    expected_prompt_codes = np.asarray(prompt["frame_codes"][:64], dtype=np.uint32)
    with torch.inference_mode():
        quantized, indices, raw = model.encode(image)
        logits = model.decode(quantized)

    actual_codes = indices[0].reshape(-1).numpy().astype(np.uint32, copy=False)
    if not np.array_equal(actual_codes, expected_prompt_codes):
        mismatch = int(np.count_nonzero(actual_codes != expected_prompt_codes))
        raise RuntimeError(f"recreated frame differs from prompt bank at {mismatch}/64 tokens")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.permute(1, 2, 0).numpy(), mode="RGB").save(output_dir / "codec-parity-input.png")
    expected_prompt_codes.tofile(output_dir / "codec-parity-codes.u32")
    raw.numpy().astype("<f4", copy=False).tofile(output_dir / "codec-parity-encoder-raw.f32")
    logits.numpy().astype("<f4", copy=False).tofile(output_dir / "codec-parity-decoder-logits.f32")
    metadata = {
        "format": "tinyworld-fsq-parity-v1",
        "prompt_id": prompt["id"],
        "input_shape": list(image.shape),
        "encoder_raw_shape": list(raw.shape),
        "decoder_logits_shape": list(logits.shape),
        "codes": expected_prompt_codes.tolist(),
    }
    (output_dir / "codec-parity.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
