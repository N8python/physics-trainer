#!/usr/bin/env python3
"""Prompt the physics transformer with six stationary balls and measure drift."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_collision_ppl import encode_frames, load_autoencoder, place_centers, sha256
from sample_orbit_continuation import component_centers, write_comparison
from sample_physics_transformer_video import (
    BOS_TOKEN_ID,
    FRAME_START_TOKEN_ID,
    FRAMES,
    decode_frames,
    extract_frame_codes,
    sample_document,
    write_media,
)
from tinyworld.online_circles import COLORS, COLOR_NAMES
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-frames", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20_260_719)
    return parser.parse_args()


def write_original_video(frames: torch.Tensor, output_dir: Path) -> Path:
    frames_dir = output_dir / "ideal_original_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    arrays = frames.permute(0, 2, 3, 1).numpy()
    for frame_index, array in enumerate(arrays):
        Image.fromarray(array).save(
            frames_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )
    output = output_dir / "ideal_stationary_original.mp4"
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


def largest_component_center(mask: np.ndarray) -> tuple[float, float, int] | None:
    seen = np.zeros(mask.shape, dtype=bool)
    best: tuple[float, float, int] | None = None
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
            for neighbor_y in range(
                max(0, current_y - 1), min(mask.shape[0], current_y + 2)
            ):
                for neighbor_x in range(
                    max(0, current_x - 1), min(mask.shape[1], current_x + 2)
                ):
                    if mask[neighbor_y, neighbor_x] and not seen[neighbor_y, neighbor_x]:
                        seen[neighbor_y, neighbor_x] = True
                        stack.append((neighbor_y, neighbor_x))
        candidate = (float(np.mean(xs)), float(np.mean(ys)), len(xs))
        if best is None or candidate[2] > best[2]:
            best = candidate
    return best if best is not None and best[2] >= 100 else None


def centers_by_color(image: np.ndarray) -> np.ndarray:
    pixels = image.astype(np.float32)
    palette = COLORS.astype(np.float32)
    distances = np.linalg.norm(
        pixels[:, :, None, :] - palette[None, None, :, :], axis=3
    )
    labels = np.argmin(distances, axis=2)
    foreground = np.linalg.norm(255.0 - pixels, axis=2) > 80.0
    centers = np.full((len(COLORS), 2), np.nan, dtype=np.float64)
    for color_index in range(len(COLORS)):
        component = largest_component_center(foreground & (labels == color_index))
        if component is not None:
            centers[color_index] = component[:2]
    return centers


def analyze(
    arrays: np.ndarray,
    ideal_arrays: np.ndarray,
    requested_centers: list[tuple[float, float]],
    color_indices: list[int],
    prompt_frames: int,
) -> dict[str, object]:
    measured = np.stack([centers_by_color(image) for image in arrays])
    ideal_reference = centers_by_color(ideal_arrays[0])
    if not np.isfinite(ideal_reference[color_indices]).all():
        raise RuntimeError("could not locate every color in the ideal FSQ reconstruction")

    continuation = measured[prompt_frames:, color_indices]
    valid = np.isfinite(continuation[:, :, 0])
    displacement = np.linalg.norm(
        continuation - ideal_reference[color_indices][None, :, :], axis=2
    )
    displacement[~valid] = np.nan
    steps = np.linalg.norm(
        np.diff(measured[:, color_indices], axis=0), axis=2
    )[prompt_frames - 1 :]
    steps[~(valid & np.vstack([np.ones((1, len(color_indices)), dtype=bool), valid[:-1]]))] = np.nan

    component_counts = [len(component_centers(image)) for image in arrays]
    detected_color_counts = np.isfinite(measured[:, color_indices, 0]).sum(axis=1)
    per_color: dict[str, object] = {}
    for slot, color_index in enumerate(color_indices):
        color_displacement = displacement[:, slot]
        color_steps = steps[:, slot]
        per_color[COLOR_NAMES[color_index]] = {
            "requested_center_xy": list(requested_centers[slot]),
            "ideal_fsq_center_xy": ideal_reference[color_index].tolist(),
            "detected_continuation_frames": int(valid[:, slot].sum()),
            "mean_displacement_pixels": float(np.nanmean(color_displacement)),
            "maximum_displacement_pixels": float(np.nanmax(color_displacement)),
            "final_displacement_pixels": float(color_displacement[-1]),
            "mean_step_pixels": float(np.nanmean(color_steps)),
        }

    return {
        "component_counts": component_counts,
        "detected_color_counts": detected_color_counts.tolist(),
        "six_component_continuation_frames": int(
            sum(count == 6 for count in component_counts[prompt_frames:])
        ),
        "all_six_colors_continuation_frames": int(
            sum(count == 6 for count in detected_color_counts[prompt_frames:])
        ),
        "continuation_frames": FRAMES - prompt_frames,
        "mean_displacement_pixels": float(np.nanmean(displacement)),
        "maximum_displacement_pixels": float(np.nanmax(displacement)),
        "mean_final_displacement_pixels": float(np.nanmean(displacement[-1])),
        "mean_step_pixels": float(np.nanmean(steps)),
        "maximum_step_pixels": float(np.nanmax(steps)),
        "implied_mean_speed_pixels_per_second": float(np.nanmean(steps) * FPS),
        "all_balls_within_4px_every_continuation_frame": bool(
            np.isfinite(displacement).all() and np.nanmax(displacement) <= 4.0
        ),
        "per_color": per_color,
        "measured_centers_by_color_xy": measured.tolist(),
    }


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.prompt_frames < FRAMES:
        raise ValueError("prompt frame count must be in [1, 63]")

    rng = random.Random(args.seed)
    centers = place_centers(rng, len(COLORS))
    color_indices = list(range(len(COLORS)))
    rng.shuffle(color_indices)
    renderer = SubpixelCircleRenderer(radius=16)
    frame = renderer.render(centers, color_indices)
    ideal_frames = frame.unsqueeze(0).repeat(FRAMES, 1, 1, 1)
    ideal_original = write_original_video(ideal_frames, output_dir)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Encoding six-ball stationary prompt on {device}", flush=True)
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
        model_path, args.temperature, args.min_p, args.seed, prompt
    )
    generated_codes = extract_frame_codes(document)
    if not np.array_equal(
        generated_codes[: args.prompt_frames], ideal_codes[: args.prompt_frames]
    ):
        raise RuntimeError("sampled document did not preserve the stationary prompt")
    np.save(output_dir / "document_tokens.npy", document)
    np.save(output_dir / "generated_frame_codes.npy", generated_codes)

    generated_arrays, fsq_payload, generated_decode_seconds = decode_frames(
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
        generated_arrays, generated_dir, FPS, args.temperature, args.min_p
    )
    ideal_video, _ideal_contact = write_media(
        ideal_arrays, ideal_dir, FPS, 0.0, 0.0
    )
    comparison = write_comparison(ideal_video, generated_video, output_dir)
    metrics = analyze(
        generated_arrays, ideal_arrays, centers, color_indices, args.prompt_frames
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
            "stationary_ball_count": len(COLORS),
            "centers_xy": [list(center) for center in centers],
            "color_order": [COLOR_NAMES[index] for index in color_indices],
        },
        "sampling": {
            "temperature": args.temperature,
            "min_p": args.min_p,
            "seed": args.seed,
            "sampling_seconds": sampling_seconds,
            "generated_tokens": int(document.size - prompt.size),
        },
        "stationarity": metrics,
        "decode_seconds": generated_decode_seconds + ideal_decode_seconds,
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
