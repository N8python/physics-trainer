#!/usr/bin/env python3
"""Prompt the physics transformer with two UCM periods and sample its continuation."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_collision_ppl import encode_frames, load_autoencoder, sha256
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
    parser.add_argument("--period-frames", type=int, default=16)
    parser.add_argument("--orbit-radius", type=float, default=70.0)
    parser.add_argument("--center-x", type=float, default=128.0)
    parser.add_argument("--center-y", type=float, default=128.0)
    parser.add_argument("--color", choices=COLOR_NAMES, default="blue")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    return parser.parse_args()


def render_ideal_orbit(
    period_frames: int,
    radius: float,
    center: tuple[float, float],
    color_name: str,
) -> tuple[torch.Tensor, np.ndarray]:
    if period_frames < 2:
        raise ValueError("period must be at least two frames")
    renderer = SubpixelCircleRenderer(radius=16)
    color_index = COLOR_NAMES.index(color_name)
    positions = np.empty((FRAMES, 2), dtype=np.float64)
    frames: list[torch.Tensor] = []
    for frame_index in range(FRAMES):
        angle = 2.0 * math.pi * frame_index / period_frames
        position = (
            center[0] + radius * math.cos(angle),
            center[1] + radius * math.sin(angle),
        )
        positions[frame_index] = position
        frames.append(renderer.render([position], [color_index]))
    return torch.stack(frames), positions


def write_original_video(frames: torch.Tensor, output_dir: Path) -> Path:
    frames_dir = output_dir / "ideal_original_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    arrays = frames.permute(0, 2, 3, 1).numpy()
    for frame_index, array in enumerate(arrays):
        Image.fromarray(array).save(
            frames_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )
    output = output_dir / "ideal_orbit_original.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(FPS),
            "-i",
            str(frames_dir / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    return output


def write_comparison(ideal: Path, generated: Path, output_dir: Path) -> Path:
    output = output_dir / "ideal_vs_generated_fsq_decoded.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(ideal),
            "-i",
            str(generated),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    return output


def component_centers(image: np.ndarray) -> list[tuple[float, float, int]]:
    mask = np.linalg.norm(255.0 - image.astype(np.float32), axis=2) > 80.0
    seen = np.zeros(mask.shape, dtype=bool)
    components: list[tuple[float, float, int]] = []
    for y, x in np.argwhere(mask):
        if seen[y, x]:
            continue
        stack = [(int(y), int(x))]
        seen[y, x] = True
        xs: list[int] = []
        ys: list[int] = []
        while stack:
            current_y, current_x = stack.pop()
            xs.append(current_x)
            ys.append(current_y)
            for neighbor_y in range(max(0, current_y - 1), min(mask.shape[0], current_y + 2)):
                for neighbor_x in range(
                    max(0, current_x - 1), min(mask.shape[1], current_x + 2)
                ):
                    if mask[neighbor_y, neighbor_x] and not seen[neighbor_y, neighbor_x]:
                        seen[neighbor_y, neighbor_x] = True
                        stack.append((neighbor_y, neighbor_x))
        if len(xs) >= 100:
            components.append((float(np.mean(xs)), float(np.mean(ys)), len(xs)))
    return sorted(components, key=lambda item: item[2], reverse=True)


def analyze_trajectory(
    arrays: np.ndarray,
    ideal_positions: np.ndarray,
    center: tuple[float, float],
    prompt_frames: int,
    period_frames: int,
    orbit_radius: float,
) -> dict[str, object]:
    component_counts: list[int] = []
    measured = np.full((FRAMES, 2), np.nan, dtype=np.float64)
    for frame_index, image in enumerate(arrays):
        components = component_centers(image)
        component_counts.append(len(components))
        if components:
            measured[frame_index] = components[0][:2]

    continuation = slice(prompt_frames, FRAMES)
    valid = np.isfinite(measured[continuation, 0])
    predicted = measured[continuation][valid]
    ideal = ideal_positions[continuation][valid]
    radii = np.linalg.norm(predicted - np.asarray(center)[None], axis=1)
    position_errors = np.linalg.norm(predicted - ideal, axis=1)
    actual_angles = np.arctan2(
        predicted[:, 1] - center[1], predicted[:, 0] - center[0]
    )
    expected_indices = np.arange(prompt_frames, FRAMES)[valid]
    expected_angles = 2.0 * math.pi * expected_indices / period_frames
    phase_errors = np.arctan2(
        np.sin(actual_angles - expected_angles), np.cos(actual_angles - expected_angles)
    )

    full_valid = np.isfinite(measured[:, 0])
    full_angles = np.unwrap(
        np.arctan2(
            measured[full_valid, 1] - center[1], measured[full_valid, 0] - center[0]
        )
    )
    full_indices = np.arange(FRAMES)[full_valid]
    continuation_cycle_advance = None
    if prompt_frames - 1 in full_indices and FRAMES - 1 in full_indices:
        start = int(np.flatnonzero(full_indices == prompt_frames - 1)[0])
        stop = int(np.flatnonzero(full_indices == FRAMES - 1)[0])
        continuation_cycle_advance = float((full_angles[stop] - full_angles[start]) / (2 * math.pi))

    return {
        "component_counts": component_counts,
        "one_object_continuation_frames": int(
            sum(count == 1 for count in component_counts[prompt_frames:])
        ),
        "continuation_frames": FRAMES - prompt_frames,
        "mean_radius_pixels": float(radii.mean()),
        "mean_absolute_radius_error_pixels": float(np.abs(radii - orbit_radius).mean()),
        "maximum_absolute_radius_error_pixels": float(np.abs(radii - orbit_radius).max()),
        "mean_position_error_vs_ideal_pixels": float(position_errors.mean()),
        "final_position_error_vs_ideal_pixels": float(position_errors[-1]),
        "mean_absolute_phase_error_degrees": float(np.degrees(np.abs(phase_errors)).mean()),
        "final_phase_error_degrees": float(np.degrees(phase_errors[-1])),
        "continuation_cycle_advance": continuation_cycle_advance,
        "expected_continuation_cycle_advance": float(
            (FRAMES - prompt_frames) / period_frames
        ),
        "measured_centers_xy": measured.tolist(),
    }


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.prompt_frames < FRAMES:
        raise ValueError("prompt frame count must be in [1, 63]")

    center = (args.center_x, args.center_y)
    ideal_frames, ideal_positions = render_ideal_orbit(
        args.period_frames, args.orbit_radius, center, args.color
    )
    ideal_original = write_original_video(ideal_frames, output_dir)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Encoding ideal orbit on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    ideal_codes = encode_frames(
        autoencoder, ideal_frames, device, args.encode_batch_size
    )
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    prompt_tokens: list[int] = [BOS_TOKEN_ID]
    for frame_codes in ideal_codes[: args.prompt_frames]:
        prompt_tokens.append(FRAME_START_TOKEN_ID)
        prompt_tokens.extend(frame_codes.reshape(-1).tolist())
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
        raise RuntimeError("sampled document did not preserve the orbit prompt")
    np.save(output_dir / "document_tokens.npy", document)
    np.save(output_dir / "generated_frame_codes.npy", generated_codes)
    np.save(output_dir / "ideal_frame_codes.npy", ideal_codes)

    generated_arrays, fsq_payload, generated_decode_seconds = decode_frames(
        generated_codes, fsq_checkpoint, 64
    )
    ideal_arrays, _ideal_payload, ideal_decode_seconds = decode_frames(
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
    ideal_video, ideal_contact = write_media(
        ideal_arrays,
        ideal_dir,
        FPS,
        0.0,
        0.0,
    )
    comparison = write_comparison(ideal_video, generated_video, output_dir)
    trajectory = analyze_trajectory(
        generated_arrays,
        ideal_positions,
        center,
        args.prompt_frames,
        args.period_frames,
        args.orbit_radius,
    )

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
            "period_frames": args.period_frames,
            "period_seconds": args.period_frames / FPS,
            "periods_shown": args.prompt_frames / args.period_frames,
            "orbit_radius_pixels": args.orbit_radius,
            "center_xy": list(center),
            "color": args.color,
            "prompt_tokens": int(prompt.size),
        },
        "sampling": {
            "temperature": args.temperature,
            "min_p": args.min_p,
            "seed": args.seed,
            "generated_tokens": int(document.size - prompt.size),
            "sampling_seconds": sampling_seconds,
            "tokens_per_second": float((document.size - prompt.size) / sampling_seconds),
        },
        "trajectory": trajectory,
        "decode_seconds": generated_decode_seconds + ideal_decode_seconds,
        "artifacts": {
            "ideal_original": str(ideal_original),
            "ideal_fsq_decoded": str(ideal_video),
            "generated_fsq_decoded": str(generated_video),
            "comparison": str(comparison),
            "generated_contact_sheet": str(generated_contact),
            "ideal_contact_sheet": str(ideal_contact),
            "results": str(output_dir / "results.json"),
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
