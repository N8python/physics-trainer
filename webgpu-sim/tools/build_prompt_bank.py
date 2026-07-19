#!/usr/bin/env python3
"""Build deterministic four-second FSQ prompt simulations for the browser demo."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


PROMPT_FRAMES = 32
FPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--hf-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20_260_719)
    return parser.parse_args()


def simulate_prompt(dataset: object, seed: int, count: int) -> tuple[torch.Tensor, dict]:
    rng = random.Random(seed)
    if count == 0:
        frames = torch.full((PROMPT_FRAMES, 3, 256, 256), 255, dtype=torch.uint8)
        return frames, {"count": 0, "colors": [], "positions": [], "velocities": []}
    space, bodies, color_indices = dataset._make_space(rng, count)
    frames: list[torch.Tensor] = []
    substeps = dataset.config.physics_hz // dataset.config.fps
    initial_positions = [list(map(float, body.position)) for body in bodies]
    velocities = [list(map(float, body.velocity)) for body in bodies]
    for frame_index in range(PROMPT_FRAMES):
        if frame_index:
            for _ in range(substeps):
                space.step(1.0 / dataset.config.physics_hz)
        positions = [(float(body.position.x), float(body.position.y)) for body in bodies]
        frames.append(dataset.renderer.render(positions, color_indices, y_up=True))
    from tinyworld.online_circles import COLOR_NAMES

    return torch.stack(frames), {
        "count": count,
        "colors": [COLOR_NAMES[index] for index in color_indices],
        "positions": initial_positions,
        "velocities": velocities,
    }


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "scripts"))
    sys.path.insert(0, str(project_root / "spark-gpt"))
    from evaluate_collision_ppl import encode_frames, load_autoencoder, sha256
    from physics_online import OnlinePhysicsVideoDataset, PhysicsVideoConfig

    checkpoint_path = args.fsq_checkpoint.expanduser().resolve()
    hf_model = args.hf_model.expanduser().resolve()
    config = PhysicsVideoConfig(empty_probability=0.0)
    dataset = OnlinePhysicsVideoDataset(
        steps=1,
        documents_per_batch=1,
        rank=0,
        world_size=1,
        seed=args.seed,
        config=config,
    )
    frames_to_encode: list[torch.Tensor] = []
    specifications: list[dict] = []
    for count in range(7):
        repeats = 1 if count == 0 else args.per_count
        for sample_index in range(repeats):
            sample_seed = args.seed + count * 10_000 + sample_index
            frames, metadata = simulate_prompt(dataset, sample_seed, count)
            metadata.update(
                {
                    "id": f"balls-{count}-sample-{sample_index}",
                    "seed": sample_seed,
                    "label": "Empty scene" if count == 0 else f"{count} ball{'s' if count != 1 else ''} · sample {sample_index + 1}",
                }
            )
            frames_to_encode.append(frames)
            specifications.append(metadata)
            print(f"simulated prompt {metadata['label']}", flush=True)

    all_frames = torch.cat(frames_to_encode)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"encoding {all_frames.shape[0]} prompt frames on {device}", flush=True)
    autoencoder = load_autoencoder(checkpoint_path, device)
    codes = encode_frames(autoencoder, all_frames, device, batch_size=64)
    codes = codes.reshape(len(specifications), PROMPT_FRAMES, 8, 8)
    prompts = []
    for metadata, sample_codes in zip(specifications, codes):
        prompts.append({**metadata, "frame_codes": sample_codes.reshape(-1).tolist()})

    # A short parity prefix and full-precision next-token logits let the browser
    # verify the q8 WebGPU port without shipping Python.
    first_codes = codes[1]
    bos = 5**6
    frame_start = 5**6 + 3
    parity_ids = [bos]
    for frame_codes in first_codes[:1]:
        parity_ids.append(frame_start)
        parity_ids.extend(frame_codes.reshape(-1).tolist())
    parity_ids = parity_ids[:65]
    from transformers import AutoModelForCausalLM

    print("computing transformer parity logits", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_model, torch_dtype=torch.float32, local_files_only=True
    ).eval()
    with torch.inference_mode():
        input_ids = torch.tensor(parity_ids, dtype=torch.long).unsqueeze(0)
        logits = model(input_ids=input_ids).logits[0, -1].float().numpy()
    top_indices = np.argpartition(logits, -32)[-32:]
    top_indices = top_indices[np.argsort(logits[top_indices])[::-1]]

    payload = {
        "format": "tinyworld-prompt-bank-v1",
        "fps": FPS,
        "prompt_frames": PROMPT_FRAMES,
        "frame_shape": [8, 8],
        "fsq_checkpoint_sha256": sha256(checkpoint_path),
        "transformer_sha256": sha256(hf_model / "model.safetensors"),
        "prompts": prompts,
        "parity": {
            "ids": parity_ids,
            "top_ids": top_indices.tolist(),
            "top_logits": logits[top_indices].tolist(),
        },
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "bytes": output.stat().st_size,
                "prompts": len(prompts),
                "frames": int(all_frames.shape[0]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
