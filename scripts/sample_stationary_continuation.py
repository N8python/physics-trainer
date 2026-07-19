#!/usr/bin/env python3
"""Prompt the physics transformer with a stationary ball and measure continuation drift."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_collision_ppl import encode_frames, load_autoencoder, sha256
from sample_orbit_continuation import component_centers, write_comparison, write_original_video
from sample_physics_transformer_video import (
    BOS_TOKEN_ID,
    FRAME_START_TOKEN_ID,
    FRAMES,
    decode_frames,
    extract_frame_codes,
    sample_document,
    write_media,
)
from tinyworld.online_circles import COLOR_NAMES
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-frames", type=int, default=32)
    parser.add_argument("--x", type=float, default=128.0)
    parser.add_argument("--y", type=float, default=128.0)
    parser.add_argument("--color", choices=COLOR_NAMES, default="blue")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20_260_719)
    return parser.parse_args()


def analyze(
    arrays: np.ndarray,
    target: tuple[float, float],
    prompt_frames: int,
) -> dict[str, object]:
    centers = np.full((FRAMES, 2), np.nan, dtype=np.float64)
    counts: list[int] = []
    for frame_index, image in enumerate(arrays):
        components = component_centers(image)
        counts.append(len(components))
        if components:
            centers[frame_index] = components[0][:2]
    continuation = centers[prompt_frames:]
    valid = np.isfinite(continuation[:, 0])
    continuation_valid = continuation[valid]
    displacement = np.linalg.norm(
        continuation_valid - np.asarray(target)[None], axis=1
    )
    valid_centers = centers[np.isfinite(centers[:, 0])]
    steps = np.linalg.norm(np.diff(valid_centers, axis=0), axis=1)
    continuation_steps = steps[prompt_frames - 1 :]
    return {
        "component_counts": counts,
        "one_object_continuation_frames": int(
            sum(count == 1 for count in counts[prompt_frames:])
        ),
        "continuation_frames": FRAMES - prompt_frames,
        "mean_displacement_from_stationary_point_pixels": float(displacement.mean()),
        "maximum_displacement_from_stationary_point_pixels": float(displacement.max()),
        "final_displacement_from_stationary_point_pixels": float(displacement[-1]),
        "mean_continuation_step_pixels": float(continuation_steps.mean()),
        "maximum_continuation_step_pixels": float(continuation_steps.max()),
        "implied_mean_speed_pixels_per_second": float(
            continuation_steps.mean() * FPS
        ),
        "measured_centers_xy": centers.tolist(),
    }


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.prompt_frames < FRAMES:
        raise ValueError("prompt frame count must be in [1, 63]")

    target = (args.x, args.y)
    renderer = SubpixelCircleRenderer(radius=16)
    color_index = COLOR_NAMES.index(args.color)
    frame = renderer.render([target], [color_index])
    ideal_frames = frame.unsqueeze(0).repeat(FRAMES, 1, 1, 1)
    ideal_original = write_original_video(ideal_frames, output_dir)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Encoding stationary prompt on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    frame_codes = encode_frames(autoencoder, frame.unsqueeze(0), device, 1)[0]
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()
    ideal_codes = np.repeat(frame_codes[None], FRAMES, axis=0)

    prompt_tokens: list[int] = [BOS_TOKEN_ID]
    for codes in ideal_codes[: args.prompt_frames]:
        prompt_tokens.append(FRAME_START_TOKEN_ID)
        prompt_tokens.extend(codes.reshape(-1).tolist())
    prompt = np.asarray(prompt_tokens, dtype=np.int32)
    document, sampling_seconds = sample_document(
        model_path,
        args.temperature,
        args.min_p,
        args.seed,
        prompt,
    )
    generated_codes = extract_frame_codes(document)
    if not np.array_equal(
        generated_codes[: args.prompt_frames], ideal_codes[: args.prompt_frames]
    ):
        raise RuntimeError("sampled document did not preserve the stationary prompt")
    np.save(output_dir / "document_tokens.npy", document)
    np.save(output_dir / "generated_frame_codes.npy", generated_codes)

    generated_arrays, fsq_payload, decode_seconds = decode_frames(
        generated_codes, fsq_checkpoint, 64
    )
    ideal_arrays, _payload, ideal_decode_seconds = decode_frames(
        ideal_codes, fsq_checkpoint, 64
    )
    generated_dir = output_dir / "generated"
    ideal_dir = output_dir / "ideal"
    generated_dir.mkdir(exist_ok=True)
    ideal_dir.mkdir(exist_ok=True)
    generated_video, generated_contact = write_media(
        generated_arrays,
        generated_dir,
        FPS,
        args.temperature,
        args.min_p,
    )
    ideal_video, _ideal_contact = write_media(
        ideal_arrays,
        ideal_dir,
        FPS,
        0.0,
        0.0,
    )
    comparison = write_comparison(ideal_video, generated_video, output_dir)
    metrics = analyze(generated_arrays, target, args.prompt_frames)

    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "fsq_checkpoint_epoch": int(fsq_payload["epoch"]) + 1,
        "fsq_checkpoint_global_step": int(fsq_payload["global_step"]),
        "prompt": {
            "frames": args.prompt_frames,
            "seconds": args.prompt_frames / FPS,
            "position_xy": list(target),
            "color": args.color,
        },
        "sampling": {
            "temperature": args.temperature,
            "min_p": args.min_p,
            "seed": args.seed,
            "sampling_seconds": sampling_seconds,
            "generated_tokens": int(document.size - prompt.size),
        },
        "stationarity": metrics,
        "decode_seconds": decode_seconds + ideal_decode_seconds,
        "artifacts": {
            "ideal_original": str(ideal_original),
            "ideal_fsq_decoded": str(ideal_video),
            "generated_fsq_decoded": str(generated_video),
            "comparison": str(comparison),
            "contact_sheet": str(generated_contact),
            "results": str(output_dir / "results.json"),
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
