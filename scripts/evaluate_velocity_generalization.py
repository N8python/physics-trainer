#!/usr/bin/env python3
"""Test whether the physics transformer preserves ID and OOD velocities."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from evaluate_collision_ppl import encode_frames, load_autoencoder, sha256
from evaluate_stationary_checkpoint_sweep import decode_code_batches
from sample_orbit_continuation import component_centers
from sample_physics_transformer_video import (
    BOS_TOKEN_ID,
    FRAME_START_TOKEN_ID,
    FRAME_STRIDE,
    FSQ_CODEBOOK_SIZE,
)
from tinyworld.online_circles import COLOR_NAMES, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FPS = 8
PROMPT_FRAMES = 8
CONTINUATION_FRAMES = 8
TOTAL_FRAMES = PROMPT_FRAMES + CONTINUATION_FRAMES
RADIUS = 16
ID_MIN = 38.0
ID_MAX = 72.0
DEFAULT_SPEEDS = (0.0, 8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0, 80.0, 88.0, 96.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speeds", type=float, nargs="+", default=DEFAULT_SPEEDS)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--generation-batch-size", type=int, default=6)
    parser.add_argument("--image-batch-size", type=int, default=64)
    return parser.parse_args()


def regime(speed: float) -> str:
    if speed < ID_MIN:
        return "ood_slow"
    if speed <= ID_MAX:
        return "id"
    return "ood_fast"


def make_scene(speed: float, trial: int, seed: int) -> tuple[torch.Tensor, np.ndarray, dict[str, object]]:
    # The same directions, colors, and transverse offsets are reused at every
    # speed, making the speed sweep paired. Centering the complete 1.875 s path
    # keeps even 96 px/s trajectories away from the walls.
    rng = random.Random(seed + trial * 1_000_003)
    angle = 2.0 * math.pi * trial / 6.0 + rng.uniform(-0.12, 0.12)
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    perpendicular = np.asarray([-direction[1], direction[0]])
    transverse_offset = rng.uniform(-10.0, 10.0)
    duration = (TOTAL_FRAMES - 1) / FPS
    midpoint = np.asarray([IMAGE_SIZE / 2, IMAGE_SIZE / 2]) + perpendicular * transverse_offset
    start = midpoint - direction * speed * duration / 2.0
    positions = np.stack([start + direction * speed * frame / FPS for frame in range(TOTAL_FRAMES)])
    margin = RADIUS + 3.0
    if np.any(positions < margin) or np.any(positions > IMAGE_SIZE - margin):
        raise ValueError(f"speed {speed:g} produces a wall-confounded trajectory")
    color_index = trial % len(COLOR_NAMES)
    renderer = SubpixelCircleRenderer(radius=RADIUS)
    frames = torch.stack(
        [renderer.render([tuple(position)], [color_index]) for position in positions]
    )
    return frames, positions, {
        "trial": trial,
        "color": COLOR_NAMES[color_index],
        "direction_xy": direction.tolist(),
        "requested_velocity_xy": (direction * speed).tolist(),
        "start_xy": start.tolist(),
    }


def make_prompts(prompt_codes: np.ndarray) -> np.ndarray:
    prompts = np.empty((prompt_codes.shape[0], 1 + PROMPT_FRAMES * FRAME_STRIDE), dtype=np.int32)
    prompts[:, 0] = BOS_TOKEN_ID
    payload = prompts[:, 1:].reshape(prompt_codes.shape[0], PROMPT_FRAMES, FRAME_STRIDE)
    payload[:, :, 0] = FRAME_START_TOKEN_ID
    payload[:, :, 1:] = prompt_codes.reshape(prompt_codes.shape[0], PROMPT_FRAMES, 64)
    return prompts


def generate_argmax_batch(model: object, prompts: np.ndarray) -> tuple[np.ndarray, float]:
    """Generate eight grammar-constrained frames with a shared batched KV cache."""
    batch = prompts.shape[0]
    cache = make_prompt_cache(model)
    started = time.perf_counter()
    logits = model(mx.array(prompts, dtype=mx.int32), cache=cache)[:, -1, :]
    generated = np.empty((batch, CONTINUATION_FRAMES * FRAME_STRIDE), dtype=np.int32)
    for step in range(generated.shape[1]):
        absolute_position = prompts.shape[1] + step
        if (absolute_position - 1) % FRAME_STRIDE == 0:
            token = mx.full((batch,), FRAME_START_TOKEN_ID, dtype=mx.int32)
        else:
            token = mx.argmax(logits[:, :FSQ_CODEBOOK_SIZE], axis=-1).astype(mx.int32)
        mx.eval(token)
        generated[:, step] = np.asarray(token)
        if step + 1 < generated.shape[1]:
            logits = model(token[:, None], cache=cache)[:, -1, :]
        if (step + 1) % 130 == 0:
            mx.clear_cache()
    elapsed = time.perf_counter() - started
    del logits, cache
    mx.clear_cache()
    payload = generated.reshape(batch, CONTINUATION_FRAMES, FRAME_STRIDE)
    if not np.all(payload[:, :, 0] == FRAME_START_TOKEN_ID):
        raise RuntimeError("generated continuation has invalid frame delimiters")
    if np.any(payload[:, :, 1:] >= FSQ_CODEBOOK_SIZE):
        raise RuntimeError("generated continuation contains a special token inside a frame")
    return payload[:, :, 1:].reshape(batch, CONTINUATION_FRAMES, 8, 8), elapsed


def locate_centers(arrays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centers = np.full((arrays.shape[0], 2), np.nan, dtype=np.float64)
    counts = np.zeros(arrays.shape[0], dtype=np.int32)
    for frame_index, image in enumerate(arrays):
        components = component_centers(image)
        counts[frame_index] = len(components)
        if components:
            centers[frame_index] = components[0][:2]
    return centers, counts


def fit_velocity(centers: np.ndarray, frame_indices: np.ndarray) -> np.ndarray:
    selected = centers[frame_indices]
    valid = np.isfinite(selected[:, 0])
    if valid.sum() < 4:
        return np.full(2, np.nan)
    times = frame_indices[valid].astype(np.float64) / FPS
    design = np.column_stack([times, np.ones_like(times)])
    return np.linalg.lstsq(design, selected[valid], rcond=None)[0][0]


def angle_error_degrees(left: np.ndarray, right: np.ndarray) -> float | None:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < 1e-6 or right_norm < 1e-6:
        return None
    cosine = float(np.clip(np.dot(left, right) / (left_norm * right_norm), -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def summarize(rows: list[dict[str, object]], selected_regime: str) -> dict[str, object]:
    chosen = [
        row
        for row in rows
        if row["valid"]
        and (
            row["regime"] == selected_regime
            or (selected_regime == "ood_all" and row["regime"] != "id")
        )
    ]
    if not chosen:
        return {"regime": selected_regime, "valid_trials": 0}
    prompt = np.asarray([row["fsq_prompt_speed_px_s"] for row in chosen])
    predicted = np.asarray([row["continuation_speed_px_s"] for row in chosen])
    vector_error = np.asarray([row["velocity_vector_error_px_s"] for row in chosen])
    speed_error = np.asarray([row["speed_error_px_s"] for row in chosen])
    angle = np.asarray(
        [row["direction_error_degrees"] for row in chosen if row["direction_error_degrees"] is not None]
    )
    moving = prompt > 1.0
    slope = float(np.polyfit(prompt, predicted, 1)[0]) if np.unique(prompt).size > 1 else None
    correlation = float(np.corrcoef(prompt, predicted)[0, 1]) if np.std(prompt) > 0 and np.std(predicted) > 0 else None
    return {
        "regime": selected_regime,
        "valid_trials": len(chosen),
        "requested_speed_range_px_s": [
            float(min(row["requested_speed_px_s"] for row in chosen)),
            float(max(row["requested_speed_px_s"] for row in chosen)),
        ],
        "speed_mae_px_s": float(np.mean(np.abs(speed_error))),
        "velocity_vector_mae_px_s": float(vector_error.mean()),
        "mean_speed_retention": float(np.mean(predicted[moving] / prompt[moving])) if moving.any() else None,
        "median_direction_error_degrees": float(np.median(angle)) if angle.size else None,
        "predicted_vs_prompt_speed_slope": slope,
        "predicted_vs_prompt_speed_correlation": correlation,
    }


def write_plot(rows: list[dict[str, object]], output: Path) -> None:
    valid = [row for row in rows if row["valid"]]
    speeds = sorted({float(row["requested_speed_px_s"]) for row in valid})
    means_prompt, means_pred, std_pred, means_error = [], [], [], []
    for speed in speeds:
        group = [row for row in valid if row["requested_speed_px_s"] == speed]
        means_prompt.append(np.mean([row["fsq_prompt_speed_px_s"] for row in group]))
        values = np.asarray([row["continuation_speed_px_s"] for row in group])
        means_pred.append(values.mean())
        std_pred.append(values.std(ddof=1) if values.size > 1 else 0.0)
        means_error.append(np.mean([row["velocity_vector_error_px_s"] for row in group]))
    means_prompt = np.asarray(means_prompt)
    means_pred = np.asarray(means_pred)
    std_pred = np.asarray(std_pred)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    for axis in (left, right):
        axis.axvspan(ID_MIN, ID_MAX, color="#2ca02c", alpha=0.12, label="Training range (38–72 px/s)")
        axis.grid(True, alpha=0.24)
    left.errorbar(means_prompt, means_pred, yerr=std_pred, fmt="o-", color="#1f77b4", capsize=3, linewidth=2)
    limit = max(max(speeds), float(np.max(means_pred))) * 1.08
    left.plot([0, limit], [0, limit], "--", color="#222222", linewidth=1.2, label="Perfect preservation")
    left.set_xlim(-2, limit)
    left.set_ylim(-2, limit)
    left.set_xlabel("Velocity implied by decoded 1 s prompt (px/s)")
    left.set_ylabel("Velocity in generated next second (px/s)")
    left.set_title("Speed preservation")
    left.legend(frameon=False, loc="upper left")

    right.plot(speeds, means_error, "o-", color="#d62728", linewidth=2)
    right.set_xlabel("Requested prompt speed (px/s)")
    right.set_ylabel("Mean vector-velocity error (px/s)")
    right.set_title("Magnitude + direction error")
    right.legend(frameon=False, loc="upper left")
    fig.suptitle("ID vs. OOD velocity generalization after an 8-frame prompt", fontsize=15)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.trials < 1:
        raise ValueError("--trials must be positive")
    speeds = [float(speed) for speed in args.speeds]
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model.expanduser().resolve()
    fsq_path = args.fsq_checkpoint.expanduser().resolve()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    scenes: list[dict[str, object]] = []
    prompt_frame_tensors: list[torch.Tensor] = []
    for speed in speeds:
        for trial in range(args.trials):
            frames, ideal_positions, metadata = make_scene(speed, trial, args.seed)
            prompt_frame_tensors.append(frames[:PROMPT_FRAMES])
            scenes.append(
                {
                    **metadata,
                    "requested_speed_px_s": speed,
                    "regime": regime(speed),
                    "ideal_positions_xy": ideal_positions.tolist(),
                }
            )

    print(f"Encoding {len(scenes)} one-second prompts on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_path, device)
    prompt_frames = torch.cat(prompt_frame_tensors)
    prompt_codes = encode_frames(autoencoder, prompt_frames, device, args.image_batch_size).reshape(
        len(scenes), PROMPT_FRAMES, 8, 8
    )
    del prompt_frames, prompt_frame_tensors
    prompts = make_prompts(prompt_codes)

    print(f"Loading transformer from {model_path}", flush=True)
    model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise RuntimeError(f"unexpected vocabulary {config['vocab_size']}")
    generated_chunks: list[np.ndarray] = []
    generation_seconds = 0.0
    for start in range(0, len(scenes), args.generation_batch_size):
        stop = min(start + args.generation_batch_size, len(scenes))
        generated, elapsed = generate_argmax_batch(model, prompts[start:stop])
        generated_chunks.append(generated)
        generation_seconds += elapsed
        print(
            json.dumps(
                {
                    "event": "generated_batch",
                    "completed": stop,
                    "total": len(scenes),
                    "seconds": round(elapsed, 3),
                }
            ),
            flush=True,
        )
    generated_codes = np.concatenate(generated_chunks)
    all_codes = np.concatenate([prompt_codes, generated_codes], axis=1)
    np.savez_compressed(output_dir / "frame_codes.npz", codes=all_codes)
    del model, generated_chunks
    mx.clear_cache()

    print(f"Decoding {all_codes.shape[0] * TOTAL_FRAMES} frames on {device}", flush=True)
    arrays = decode_code_batches(autoencoder, all_codes, device, args.image_batch_size)
    rows: list[dict[str, object]] = []
    for scene, images in zip(scenes, arrays):
        centers, component_counts = locate_centers(images)
        prompt_velocity = fit_velocity(centers, np.arange(PROMPT_FRAMES))
        continuation_velocity = fit_velocity(centers, np.arange(PROMPT_FRAMES - 1, TOTAL_FRAMES))
        requested_velocity = np.asarray(scene["requested_velocity_xy"], dtype=np.float64)
        valid = bool(np.isfinite(prompt_velocity).all() and np.isfinite(continuation_velocity).all())
        prompt_speed = float(np.linalg.norm(prompt_velocity)) if valid else None
        continuation_speed = float(np.linalg.norm(continuation_velocity)) if valid else None
        row = {
            **{key: value for key, value in scene.items() if key != "ideal_positions_xy"},
            "valid": valid,
            "fsq_prompt_velocity_xy": prompt_velocity.tolist(),
            "fsq_prompt_speed_px_s": prompt_speed,
            "continuation_velocity_xy": continuation_velocity.tolist(),
            "continuation_speed_px_s": continuation_speed,
            "speed_error_px_s": (continuation_speed - prompt_speed) if valid else None,
            "velocity_vector_error_px_s": (
                float(np.linalg.norm(continuation_velocity - prompt_velocity)) if valid else None
            ),
            "direction_error_degrees": (
                angle_error_degrees(continuation_velocity, prompt_velocity) if valid else None
            ),
            "requested_velocity_vector_error_px_s": (
                float(np.linalg.norm(continuation_velocity - requested_velocity)) if valid else None
            ),
            "single_component_continuation_fraction": float(
                np.mean(component_counts[PROMPT_FRAMES:] == 1)
            ),
            "measured_centers_xy": centers.tolist(),
        }
        rows.append(row)

    speed_rows: list[dict[str, object]] = []
    for speed in speeds:
        group = [row for row in rows if row["requested_speed_px_s"] == speed and row["valid"]]
        speed_rows.append(
            {
                "requested_speed_px_s": speed,
                "regime": regime(speed),
                "valid_trials": len(group),
                "fsq_prompt_speed_mean_px_s": float(np.mean([row["fsq_prompt_speed_px_s"] for row in group])),
                "continuation_speed_mean_px_s": float(np.mean([row["continuation_speed_px_s"] for row in group])),
                "continuation_speed_std_px_s": float(np.std([row["continuation_speed_px_s"] for row in group], ddof=1)) if len(group) > 1 else 0.0,
                "velocity_vector_error_mean_px_s": float(np.mean([row["velocity_vector_error_px_s"] for row in group])),
                "direction_error_median_degrees": float(np.median([row["direction_error_degrees"] for row in group if row["direction_error_degrees"] is not None])) if speed > 0 else None,
            }
        )

    summaries = {
        name: summarize(rows, name)
        for name in ("id", "ood_all", "ood_slow", "ood_fast")
    }
    plot_path = output_dir / "velocity_generalization.png"
    write_plot(rows, plot_path)
    csv_path = output_dir / "per_speed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(speed_rows[0]))
        writer.writeheader()
        writer.writerows(speed_rows)
    results_path = output_dir / "results.json"
    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_path),
        "fsq_checkpoint_sha256": sha256(fsq_path),
        "design": {
            "prompt_frames": PROMPT_FRAMES,
            "prompt_seconds": PROMPT_FRAMES / FPS,
            "continuation_frames": CONTINUATION_FRAMES,
            "continuation_seconds": CONTINUATION_FRAMES / FPS,
            "sampling": "temperature-0 argmax",
            "training_speed_range_px_s": [ID_MIN, ID_MAX],
            "speeds_px_s": speeds,
            "paired_trials_per_speed": args.trials,
            "wall_collisions": "none; complete prompt and measurement paths remain inside the arena",
            "measurement": "least-squares CV center velocity; continuation fit includes the prompt-to-generation boundary step",
        },
        "regime_summaries": summaries,
        "per_speed": speed_rows,
        "trials": rows,
        "generation_seconds": generation_seconds,
        "artifacts": {
            "plot": str(plot_path),
            "per_speed_csv": str(csv_path),
            "frame_codes": str(output_dir / "frame_codes.npz"),
            "results": str(results_path),
        },
    }
    results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "done", "regime_summaries": summaries, "artifacts": result["artifacts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
