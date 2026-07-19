#!/usr/bin/env python3
"""Measure six-ball stationary continuation drift across transformer checkpoints."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from PIL import Image, ImageDraw, ImageFont

from evaluate_collision_ppl import encode_frames, load_autoencoder, place_centers, sha256
from sample_multi_stationary_continuation import analyze
from sample_physics_transformer_video import (
    BOS_TOKEN_ID,
    DOCUMENT_TOKENS,
    FRAME_START_TOKEN_ID,
    FRAMES,
    FSQ_CODEBOOK_SIZE,
    extract_frame_codes,
    grammar_processor,
)
from tinyworld.online_circles import COLORS, COLOR_NAMES
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-frames", type=int, default=32)
    parser.add_argument("--scene-seed", type=int, default=20_260_719)
    parser.add_argument("--sample-seed", type=int, default=20_260_719)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    return parser.parse_args()


def sample_loaded_model(
    model: object,
    prompt_tokens: np.ndarray,
    temperature: float,
    min_p: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    mx.random.seed(seed)
    sampler = make_sampler(temp=temperature, min_p=min_p)
    prompt = mx.array(prompt_tokens, dtype=mx.int32)
    tokens_to_generate = DOCUMENT_TOKENS - int(prompt_tokens.size)
    position_offset = int(prompt_tokens.size) - 1
    generated: list[int] = []
    started = time.perf_counter()
    for token, _logprobs in generate_step(
        prompt,
        model,
        max_tokens=tokens_to_generate,
        sampler=sampler,
        logits_processors=[
            lambda tokens, logits: grammar_processor(tokens, logits, position_offset)
        ],
    ):
        generated.append(int(token))
    elapsed = time.perf_counter() - started
    document = np.asarray([*prompt_tokens.tolist(), *generated], dtype=np.int32)
    if document.shape != (DOCUMENT_TOKENS,):
        raise RuntimeError(f"sampled {document.size} tokens, expected {DOCUMENT_TOKENS}")
    return document, elapsed


@torch.inference_mode()
def decode_code_batches(
    autoencoder: object,
    codes: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    flat_codes = codes.reshape(-1, 8, 8)
    indices = torch.from_numpy(flat_codes.astype(np.int64, copy=False))
    decoded: list[torch.Tensor] = []
    for start in range(0, indices.shape[0], batch_size):
        batch = indices[start : start + batch_size].to(device)
        quantized = autoencoder.quantizer.indices_to_codes(batch).permute(0, 3, 1, 2)
        decoded.append(torch.sigmoid(autoencoder.decode(quantized)).cpu())
    images = torch.cat(decoded).clamp(0.0, 1.0).mul(255).round().byte()
    arrays = images.permute(0, 2, 3, 1).numpy()
    return arrays.reshape(*codes.shape[:-2], 256, 256, 3)


def checkpoint_summary(step: int, runs: list[dict[str, object]]) -> dict[str, object]:
    speeds = np.asarray([run["implied_mean_speed_pixels_per_second"] for run in runs])
    mean_displacements = np.asarray([run["mean_displacement_pixels"] for run in runs])
    final_displacements = np.asarray([run["mean_final_displacement_pixels"] for run in runs])
    max_displacements = np.asarray([run["maximum_displacement_pixels"] for run in runs])
    retained = np.asarray(
        [
            run["all_six_colors_continuation_frames"] / run["continuation_frames"]
            for run in runs
        ]
    )
    return {
        "step": step,
        "samples": len(runs),
        "implied_speed_mean_pixels_per_second": float(speeds.mean()),
        "implied_speed_std_pixels_per_second": float(speeds.std(ddof=1)),
        "implied_speed_median_pixels_per_second": float(np.median(speeds)),
        "implied_speed_min_pixels_per_second": float(speeds.min()),
        "implied_speed_max_pixels_per_second": float(speeds.max()),
        "mean_displacement_mean_pixels": float(mean_displacements.mean()),
        "final_displacement_mean_pixels": float(final_displacements.mean()),
        "maximum_displacement_mean_pixels": float(max_displacements.mean()),
        "six_color_retention_fraction": float(retained.mean()),
        "per_sample_implied_speeds_pixels_per_second": speeds.tolist(),
        "runs": runs,
    }


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def write_chart(summaries: list[dict[str, object]], output: Path) -> None:
    width, height = 960, 560
    left, right, top, bottom = 100, 40, 65, 85
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(24)
    label_font = load_font(17)
    tick_font = load_font(14)
    steps = np.asarray([entry["step"] for entry in summaries], dtype=np.float64)
    means = np.asarray(
        [entry["implied_speed_mean_pixels_per_second"] for entry in summaries]
    )
    stds = np.asarray(
        [entry["implied_speed_std_pixels_per_second"] for entry in summaries]
    )
    y_max = max(10.0, float(np.max(means + stds)) * 1.15)

    def x_coord(step: float) -> float:
        return left + (step - steps.min()) / max(1.0, steps.max() - steps.min()) * (
            width - left - right
        )

    def y_coord(value: float) -> float:
        return height - bottom - value / y_max * (height - top - bottom)

    draw.text((width // 2, 20), "Stationary six-ball drift vs. training", fill="black", font=title_font, anchor="ma")
    for fraction in np.linspace(0.0, 1.0, 6):
        value = fraction * y_max
        y = y_coord(value)
        draw.line((left, y, width - right, y), fill=(225, 225, 225), width=1)
        draw.text((left - 12, y), f"{value:.1f}", fill="black", font=tick_font, anchor="rm")
    draw.line((left, top, left, height - bottom), fill="black", width=2)
    draw.line((left, height - bottom, width - right, height - bottom), fill="black", width=2)

    points = [(x_coord(step), y_coord(mean)) for step, mean in zip(steps, means)]
    if len(points) > 1:
        draw.line(points, fill=(30, 100, 210), width=4)
    for step, mean, std, (x, y) in zip(steps, means, stds, points):
        low_y = y_coord(max(0.0, mean - std))
        high_y = y_coord(mean + std)
        draw.line((x, low_y, x, high_y), fill=(30, 100, 210), width=2)
        draw.line((x - 6, low_y, x + 6, low_y), fill=(30, 100, 210), width=2)
        draw.line((x - 6, high_y, x + 6, high_y), fill=(30, 100, 210), width=2)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(30, 100, 210))
        draw.text((x, height - bottom + 12), f"{int(step / 1000)}k", fill="black", font=tick_font, anchor="ma")
        draw.text((x, y - 13), f"{mean:.2f}", fill=(20, 70, 150), font=tick_font, anchor="ms")

    draw.text((width // 2, height - 22), "Transformer training step", fill="black", font=label_font, anchor="ma")
    y_label = "Implied speed (px/s)"
    label_box = label_font.getbbox(y_label)
    label_image = Image.new(
        "RGBA",
        (label_box[2] - label_box[0] + 16, label_box[3] - label_box[1] + 16),
        (255, 255, 255, 0),
    )
    ImageDraw.Draw(label_image).text((8, 8), y_label, fill="black", font=label_font)
    label_image = label_image.rotate(90, expand=True)
    image.paste(
        label_image,
        (18, (height - label_image.height) // 2),
        label_image,
    )
    image.save(output)


def main() -> None:
    args = parse_args()
    if len(args.models) != len(args.steps):
        raise ValueError("--models and --steps must have the same length")
    if args.samples < 2:
        raise ValueError("use at least two samples so checkpoint variance is measurable")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    models = [path.expanduser().resolve() for path in args.models]

    rng = random.Random(args.scene_seed)
    centers = place_centers(rng, len(COLORS))
    color_indices = list(range(len(COLORS)))
    rng.shuffle(color_indices)
    renderer = SubpixelCircleRenderer(radius=16)
    frame = renderer.render(centers, color_indices)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ encoder/decoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    frame_codes = encode_frames(autoencoder, frame.unsqueeze(0), device, 1)[0]
    ideal_codes = np.repeat(frame_codes[None], FRAMES, axis=0)
    ideal_one = decode_code_batches(autoencoder, frame_codes[None], device)[0]
    ideal_arrays = np.repeat(ideal_one[None], FRAMES, axis=0)

    prompt_tokens: list[int] = [BOS_TOKEN_ID]
    for codes in ideal_codes[: args.prompt_frames]:
        prompt_tokens.append(FRAME_START_TOKEN_ID)
        prompt_tokens.extend(codes.reshape(-1).tolist())
    prompt = np.asarray(prompt_tokens, dtype=np.int32)
    sample_seeds = [args.sample_seed + offset for offset in range(args.samples)]
    checkpoint_results: list[dict[str, object]] = []

    for checkpoint_index, (step, model_path) in enumerate(zip(args.steps, models), start=1):
        print(
            f"Checkpoint {checkpoint_index}/{len(models)}: step {step:,} ({model_path})",
            flush=True,
        )
        model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
        if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
            raise RuntimeError(f"unexpected vocabulary for step {step}")
        generated_codes: list[np.ndarray] = []
        sampling_seconds: list[float] = []
        for sample_index, sample_seed in enumerate(sample_seeds, start=1):
            document, elapsed = sample_loaded_model(
                model, prompt, args.temperature, args.min_p, sample_seed
            )
            codes = extract_frame_codes(document)
            generated_codes.append(codes)
            sampling_seconds.append(elapsed)
            print(
                f"  sample {sample_index}/{args.samples} seed={sample_seed} "
                f"sample_seconds={elapsed:.2f}",
                flush=True,
            )
        decoded = decode_code_batches(
            autoencoder, np.stack(generated_codes), device, batch_size=64
        )
        runs: list[dict[str, object]] = []
        for sample_index, (sample_seed, arrays) in enumerate(
            zip(sample_seeds, decoded), start=1
        ):
            metrics = analyze(
                arrays, ideal_arrays, centers, color_indices, args.prompt_frames
            )
            compact_metrics = {
                key: value
                for key, value in metrics.items()
                if key not in {"measured_centers_by_color_xy", "component_counts", "detected_color_counts"}
            }
            compact_metrics["sample_seed"] = sample_seed
            compact_metrics["sampling_seconds"] = sampling_seconds[sample_index - 1]
            runs.append(compact_metrics)
        summary = checkpoint_summary(step, runs)
        summary["model"] = str(model_path)
        summary["model_sha256"] = sha256(model_path / "model.safetensors")
        checkpoint_results.append(summary)
        print(
            f"  result speed={summary['implied_speed_mean_pixels_per_second']:.3f}"
            f"+/-{summary['implied_speed_std_pixels_per_second']:.3f} px/s "
            f"final_drift={summary['final_displacement_mean_pixels']:.3f}px",
            flush=True,
        )
        del model, decoded, generated_codes
        gc.collect()
        mx.clear_cache()

    result = {
        "event": "done",
        "evaluation": "six_distinct_color_stationary_balls_after_four_second_prompt",
        "scene_seed": args.scene_seed,
        "sample_seeds": sample_seeds,
        "temperature": args.temperature,
        "min_p": args.min_p,
        "prompt_frames": args.prompt_frames,
        "prompt_seconds": args.prompt_frames / FPS,
        "continuation_frames": FRAMES - args.prompt_frames,
        "continuation_seconds": (FRAMES - args.prompt_frames) / FPS,
        "positions_xy": [list(center) for center in centers],
        "color_order": [COLOR_NAMES[index] for index in color_indices],
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "checkpoints": checkpoint_results,
    }
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    csv_path = output_dir / "summary.csv"
    columns = [
        "step",
        "samples",
        "implied_speed_mean_pixels_per_second",
        "implied_speed_std_pixels_per_second",
        "implied_speed_median_pixels_per_second",
        "implied_speed_min_pixels_per_second",
        "implied_speed_max_pixels_per_second",
        "mean_displacement_mean_pixels",
        "final_displacement_mean_pixels",
        "maximum_displacement_mean_pixels",
        "six_color_retention_fraction",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(checkpoint_results)
    chart_path = output_dir / "stationarity_speed_vs_step.png"
    write_chart(checkpoint_results, chart_path)
    print(json.dumps({"event": "done", "results": str(results_path), "csv": str(csv_path), "chart": str(chart_path)}), flush=True)


if __name__ == "__main__":
    main()
