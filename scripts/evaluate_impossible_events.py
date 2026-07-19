#!/usr/bin/env python3
"""Measure frame-wise perplexity spikes caused by impossible physics events."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
import pymunk
import torch
from mlx_lm import load
from PIL import Image, ImageDraw, ImageFont

from evaluate_collision_ppl import (
    BALL_CATEGORY,
    DOCUMENT_TOKENS,
    FPS,
    FRAMES,
    FSQ_CODEBOOK_SIZE,
    PHYSICS_HZ,
    RADIUS,
    WALL_CATEGORY,
    BallSpec,
    encode_frames,
    load_autoencoder,
    make_document,
    make_space,
    score_pair,
    sha256,
    splitmix64,
)
from tinyworld.online_circles import COLORS, COLOR_NAMES, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


VARIANTS = (
    "control",
    "teleport",
    "reverse",
    "stop",
    "color_change",
    "disappear",
    "appearance",
)
ANOMALIES = VARIANTS[1:]
LABELS = {
    "control": "Normal continuation",
    "teleport": "Teleport",
    "reverse": "Instant reversal",
    "stop": "Instant stop",
    "color_change": "Color mutation",
    "disappear": "Disappearance",
    "appearance": "Spontaneous appearance",
}
PLOT_COLORS = {
    "control": "#111111",
    "teleport": "#d62728",
    "reverse": "#ff7f0e",
    "stop": "#9467bd",
    "color_change": "#17becf",
    "disappear": "#2ca02c",
    "appearance": "#1f77b4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--event-frame", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def sample_candidate(seed: int, pair_index: int, attempt: int) -> BallSpec:
    # Nest the mixing so (pair, attempt) cannot alias after swapping the two
    # integers (a symmetric XOR caused exactly that in an early smoke run).
    stream = splitmix64(splitmix64(seed ^ pair_index) ^ attempt)
    rng = random.Random(stream)
    padding = RADIUS + 8.0
    speed = rng.uniform(38.0, 72.0)
    direction = rng.uniform(0.0, 2.0 * math.pi)
    angular_speed = rng.uniform(0.55, 1.8)
    return BallSpec(
        position=(
            rng.uniform(padding, IMAGE_SIZE - padding),
            rng.uniform(padding, IMAGE_SIZE - padding),
        ),
        velocity=(speed * math.cos(direction), speed * math.sin(direction)),
        angular_velocity=angular_speed if rng.random() < 0.5 else -angular_speed,
        color_index=rng.randrange(len(COLORS)),
    )


def position_at_frame(spec: BallSpec, frame_index: int) -> tuple[float, float]:
    space, bodies = make_space([spec], collisions_enabled=True)
    substeps = PHYSICS_HZ // FPS
    for _frame in range(1, frame_index + 1):
        for _ in range(substeps):
            space.step(1.0 / PHYSICS_HZ)
    return float(bodies[0].position.x), float(bodies[0].position.y)


def sample_scene(seed: int, pair_index: int, event_frame: int) -> BallSpec:
    # Keep the intervention away from walls so reversal/stop are not confused
    # with ordinary wall contact at the anomaly frame.
    event_padding = RADIUS + 32.0
    for attempt in range(1_000):
        spec = sample_candidate(seed, pair_index, attempt)
        x, y = position_at_frame(spec, event_frame)
        if (
            event_padding <= x <= IMAGE_SIZE - event_padding
            and event_padding <= y <= IMAGE_SIZE - event_padding
        ):
            return spec
    raise RuntimeError(f"could not sample a wall-free event for pair {pair_index}")


def add_ball(
    space: pymunk.Space,
    position: tuple[float, float],
    velocity: tuple[float, float],
    angular_velocity: float,
) -> pymunk.Body:
    mass = math.pi * RADIUS**2 / 1_000.0
    moment = pymunk.moment_for_circle(mass, 0.0, RADIUS)
    body = pymunk.Body(mass, moment)
    body.position = position
    body.velocity = velocity
    body.angular_velocity = angular_velocity
    shape = pymunk.Circle(body, RADIUS)
    shape.elasticity = 0.94
    shape.friction = 0.08
    shape.filter = pymunk.ShapeFilter(
        categories=BALL_CATEGORY, mask=WALL_CATEGORY | BALL_CATEGORY
    )
    space.add(body, shape)
    return body


def farthest_corner(position: tuple[float, float]) -> tuple[float, float]:
    margin = RADIUS + 8.0
    corners = (
        (margin, margin),
        (margin, IMAGE_SIZE - margin),
        (IMAGE_SIZE - margin, margin),
        (IMAGE_SIZE - margin, IMAGE_SIZE - margin),
    )
    return max(corners, key=lambda point: math.dist(point, position))


def simulate_variant(
    spec: BallSpec,
    variant: str,
    event_frame: int,
    renderer: SubpixelCircleRenderer,
    seed: int,
    pair_index: int,
) -> tuple[torch.Tensor, list[list[list[float]]], list[list[str]]]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    space, bodies = make_space([spec], collisions_enabled=True)
    color_indices = [spec.color_index]
    visible = [True]
    substeps = PHYSICS_HZ // FPS
    frames: list[torch.Tensor] = []
    positions_by_frame: list[list[list[float]]] = []
    colors_by_frame: list[list[str]] = []
    event_rng = random.Random(splitmix64(seed ^ pair_index ^ 0xA11CE))

    for frame_index in range(FRAMES):
        if frame_index:
            for _ in range(substeps):
                space.step(1.0 / PHYSICS_HZ)

        if frame_index == event_frame:
            body = bodies[0]
            if variant == "teleport":
                body.position = farthest_corner((float(body.position.x), float(body.position.y)))
            elif variant == "reverse":
                body.velocity = (-body.velocity.x, -body.velocity.y)
                body.angular_velocity *= -1.0
            elif variant == "stop":
                body.velocity = (0.0, 0.0)
                body.angular_velocity = 0.0
            elif variant == "color_change":
                choices = [index for index in range(len(COLORS)) if index != color_indices[0]]
                color_indices[0] = event_rng.choice(choices)
            elif variant == "disappear":
                visible[0] = False
            elif variant == "appearance":
                current = (float(body.position.x), float(body.position.y))
                new_position = farthest_corner(current)
                speed = event_rng.uniform(38.0, 72.0)
                angle = event_rng.uniform(0.0, 2.0 * math.pi)
                new_body = add_ball(
                    space,
                    new_position,
                    (speed * math.cos(angle), speed * math.sin(angle)),
                    event_rng.uniform(-1.8, 1.8),
                )
                bodies.append(new_body)
                color_indices.append(
                    event_rng.choice(
                        [index for index in range(len(COLORS)) if index != color_indices[0]]
                    )
                )
                visible.append(True)

        render_positions = [
            (float(body.position.x), float(body.position.y))
            for body, is_visible in zip(bodies, visible)
            if is_visible
        ]
        render_colors = [
            color for color, is_visible in zip(color_indices, visible) if is_visible
        ]
        frames.append(renderer.render(render_positions, render_colors, y_up=True))
        positions_by_frame.append(
            [[float(body.position.x), float(body.position.y)] for body in bodies]
        )
        colors_by_frame.append([COLOR_NAMES[index] for index in render_colors])
    return torch.stack(frames), positions_by_frame, colors_by_frame


def bootstrap_mean_ci(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    draws = rng.integers(0, values.shape[0], size=(samples, values.shape[0]))
    means = values[draws].mean(axis=1)
    return np.quantile(means, 0.025, axis=0), np.quantile(means, 0.975, axis=0)


def write_contact_sheet(
    frames_by_variant: dict[str, torch.Tensor], event_frame: int, path: Path
) -> None:
    chosen_frames = (event_frame - 1, event_frame, min(event_frame + 1, FRAMES - 1))
    tile = 256
    label_height = 30
    canvas = Image.new(
        "RGB", (tile * len(chosen_frames), (tile + label_height) * len(VARIANTS)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for row, variant in enumerate(VARIANTS):
        y = row * (tile + label_height)
        draw.text((8, y + 8), LABELS[variant], fill=PLOT_COLORS[variant], font=font)
        for column, frame_index in enumerate(chosen_frames):
            array = frames_by_variant[variant][frame_index].permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray(array), (column * tile, y + label_height))
            draw.text(
                (column * tile + 8, y + label_height + 8),
                f"frame {frame_index}",
                fill="black",
                font=font,
            )
    canvas.save(path)


def plot_results(
    frame_mean_nll: np.ndarray,
    event_frame: int,
    output_png: Path,
    output_pdf: Path,
) -> None:
    mean_nll = frame_mean_nll.mean(axis=0)
    ratios = np.exp(mean_nll[:, :] - mean_nll[0:1, :])
    frames = np.arange(FRAMES)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )
    fig, axis = plt.subplots(figsize=(11.5, 5.4), constrained_layout=True)
    for index, variant in enumerate(ANOMALIES, start=1):
        axis.plot(
            frames,
            ratios[index],
            color=PLOT_COLORS[variant],
            linewidth=2.2,
            label=LABELS[variant],
        )
        axis.scatter(
            [event_frame],
            [ratios[index, event_frame]],
            color=PLOT_COLORS[variant],
            s=28,
            zorder=4,
        )
    axis.axhline(1.0, color="#111111", linewidth=1.1, linestyle=":")
    axis.axvspan(event_frame - 0.5, event_frame + 0.5, color="#ffcf33", alpha=0.24)
    axis.axvline(event_frame, color="#b22222", linestyle="--", linewidth=1.4)
    axis.text(
        event_frame + 0.55,
        0.98,
        f"intervention\nframe {event_frame} ({event_frame / FPS:.1f} s)",
        color="#8b0000",
        transform=axis.get_xaxis_transform(),
        ha="left",
        va="top",
        fontweight="bold",
    )
    axis.set_xlim(max(0, event_frame - 8), min(FRAMES - 1, event_frame + 16))
    axis.set_yscale("log")
    axis.set_xlabel("Frame (8 FPS)")
    axis.set_ylabel("PPL ratio (anomaly / matched control)")
    axis.set_title("Anomaly / matched-control PPL ratio by frame")
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(ncol=2, loc="upper right", frameon=False)

    fig.savefig(output_png, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.pairs < 1:
        raise ValueError("--pairs must be positive")
    if not 1 <= args.event_frame < FRAMES:
        raise ValueError(f"--event-frame must be in [1, {FRAMES - 1}]")
    if args.score_batch_size < 1:
        raise ValueError("--score-batch-size must be positive")

    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    renderer = SubpixelCircleRenderer(radius=RADIUS)

    print(f"Loading FSQ encoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    all_codes: list[np.ndarray] = []
    scene_rows: list[dict[str, object]] = []
    preview_frames: dict[str, torch.Tensor] | None = None
    generation_started = time.perf_counter()
    for pair_index in range(args.pairs):
        spec = sample_scene(args.seed, pair_index, args.event_frame)
        frames_by_variant: dict[str, torch.Tensor] = {}
        metadata_by_variant: dict[str, dict[str, object]] = {}
        for variant in VARIANTS:
            frames, positions, colors = simulate_variant(
                spec, variant, args.event_frame, renderer, args.seed, pair_index
            )
            frames_by_variant[variant] = frames
            metadata_by_variant[variant] = {
                "event_position_xy": positions[args.event_frame],
                "event_visible_colors": colors[args.event_frame],
            }
        control = frames_by_variant["control"]
        for variant in ANOMALIES:
            if not torch.equal(
                control[: args.event_frame], frames_by_variant[variant][: args.event_frame]
            ):
                raise RuntimeError(f"{variant} differs from control before event frame")

        encoded = encode_frames(
            autoencoder,
            torch.cat([frames_by_variant[name] for name in VARIANTS]),
            device,
            args.encode_batch_size,
        ).reshape(len(VARIANTS), FRAMES, 8, 8)
        for variant_index, variant in enumerate(ANOMALIES, start=1):
            if not np.array_equal(
                encoded[0, : args.event_frame],
                encoded[variant_index, : args.event_frame],
            ):
                raise RuntimeError(f"{variant} FSQ codes differ before event frame")
        all_codes.append(encoded)
        event_position = position_at_frame(spec, args.event_frame)
        scene_rows.append(
            {
                "pair_index": pair_index,
                "initial_spec": asdict(spec),
                "initial_color": COLOR_NAMES[spec.color_index],
                "natural_event_position_xy": list(event_position),
                "variants": metadata_by_variant,
            }
        )
        if preview_frames is None:
            preview_frames = frames_by_variant
        print(
            json.dumps(
                {
                    "event": "encoded_scene",
                    "scene": pair_index + 1,
                    "total_scenes": args.pairs,
                    "initial_color": COLOR_NAMES[spec.color_index],
                    "event_position_xy": [round(value, 2) for value in event_position],
                }
            ),
            flush=True,
        )

    codes = np.stack(all_codes)
    np.savez_compressed(output_dir / "codes.npz", codes=codes)
    if preview_frames is None:
        raise RuntimeError("no preview frames generated")
    contact_sheet = output_dir / "anomaly_contact_sheet.png"
    write_contact_sheet(preview_frames, args.event_frame, contact_sheet)
    generation_seconds = time.perf_counter() - generation_started
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    transformer, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")

    frame_mean_nll = np.empty((args.pairs, len(VARIANTS), FRAMES), dtype=np.float64)
    scoring_started = time.perf_counter()
    for pair_index in range(args.pairs):
        documents = np.stack([make_document(item) for item in codes[pair_index]])
        for start in range(0, len(VARIANTS), args.score_batch_size):
            stop = min(start + args.score_batch_size, len(VARIANTS))
            nll, targets = score_pair(transformer, documents[start:stop])
            if not np.all(targets[:, 1 : 1 + 64] < FSQ_CODEBOOK_SIZE):
                raise RuntimeError("unexpected target alignment in first frame")
            for local_index in range(stop - start):
                for frame_index in range(FRAMES):
                    token_start = 1 + frame_index * 65
                    token_stop = token_start + 64
                    frame_mean_nll[
                        pair_index, start + local_index, frame_index
                    ] = nll[local_index, token_start:token_stop].mean()
            print(
                json.dumps(
                    {
                        "event": "scored_batch",
                        "scene": pair_index + 1,
                        "total_scenes": args.pairs,
                        "variants": list(VARIANTS[start:stop]),
                    }
                ),
                flush=True,
            )

    mx.clear_cache()
    scoring_seconds = time.perf_counter() - scoring_started
    pre_event_max_abs_delta_nll = float(
        np.max(
            np.abs(
                frame_mean_nll[:, 1:, : args.event_frame]
                - frame_mean_nll[:, 0:1, : args.event_frame]
            )
        )
    )
    aggregate_mean_nll = frame_mean_nll.mean(axis=0)
    aggregate_ppl = np.exp(aggregate_mean_nll)
    delta_nll = frame_mean_nll[:, 1:, :] - frame_mean_nll[:, 0:1, :]
    aggregate_ratio = np.exp(delta_nll.mean(axis=0))

    bootstrap_rng = np.random.default_rng(args.seed ^ 0xB0057)
    ratio_ci_low_nll, ratio_ci_high_nll = bootstrap_mean_ci(
        delta_nll, args.bootstrap_samples, bootstrap_rng
    )
    ratio_ci_low = np.exp(ratio_ci_low_nll)
    ratio_ci_high = np.exp(ratio_ci_high_nll)

    summaries: dict[str, dict[str, object]] = {}
    for anomaly_index, variant in enumerate(ANOMALIES):
        event_delta = delta_nll[:, anomaly_index, args.event_frame]
        event_boot_low, event_boot_high = bootstrap_mean_ci(
            event_delta[:, None], args.bootstrap_samples, bootstrap_rng
        )
        post = slice(args.event_frame, FRAMES)
        peak_relative = int(np.argmax(aggregate_ratio[anomaly_index, post]))
        peak_frame = args.event_frame + peak_relative
        summaries[variant] = {
            "label": LABELS[variant],
            "event_frame_control_ppl": float(aggregate_ppl[0, args.event_frame]),
            "event_frame_anomaly_ppl": float(
                aggregate_ppl[anomaly_index + 1, args.event_frame]
            ),
            "event_frame_ppl_ratio": float(
                aggregate_ratio[anomaly_index, args.event_frame]
            ),
            "event_frame_ppl_ratio_bootstrap_95ci": [
                float(math.exp(event_boot_low.item())),
                float(math.exp(event_boot_high.item())),
            ],
            "event_frame_higher_fraction": float((event_delta > 0).mean()),
            "post_event_geometric_mean_ppl_ratio": float(
                math.exp(delta_nll[:, anomaly_index, post].mean())
            ),
            "peak_post_event_ratio": float(
                aggregate_ratio[anomaly_index, peak_frame]
            ),
            "peak_post_event_frame": peak_frame,
        }

    plot_png = output_dir / "frame_perplexity.png"
    plot_pdf = output_dir / "frame_perplexity.pdf"
    plot_results(frame_mean_nll, args.event_frame, plot_png, plot_pdf)

    csv_path = output_dir / "frame_perplexity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["frame", "time_seconds"]
        for variant in VARIANTS:
            fieldnames.extend([f"{variant}_mean_nll", f"{variant}_aggregate_ppl"])
        for variant in ANOMALIES:
            fieldnames.extend(
                [
                    f"{variant}_over_control_ppl_ratio",
                    f"{variant}_ratio_ci_low",
                    f"{variant}_ratio_ci_high",
                ]
            )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for frame_index in range(FRAMES):
            row: dict[str, object] = {
                "frame": frame_index,
                "time_seconds": frame_index / FPS,
            }
            for variant_index, variant in enumerate(VARIANTS):
                row[f"{variant}_mean_nll"] = aggregate_mean_nll[variant_index, frame_index]
                row[f"{variant}_aggregate_ppl"] = aggregate_ppl[variant_index, frame_index]
            for anomaly_index, variant in enumerate(ANOMALIES):
                row[f"{variant}_over_control_ppl_ratio"] = aggregate_ratio[
                    anomaly_index, frame_index
                ]
                row[f"{variant}_ratio_ci_low"] = ratio_ci_low[
                    anomaly_index, frame_index
                ]
                row[f"{variant}_ratio_ci_high"] = ratio_ci_high[
                    anomaly_index, frame_index
                ]
            writer.writerow(row)

    results_path = output_dir / "results.json"
    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "design": {
            "matched_scenes": args.pairs,
            "frames": FRAMES,
            "fps": FPS,
            "event_frame": args.event_frame,
            "event_time_seconds": args.event_frame / FPS,
            "variants": list(VARIANTS),
            "matching": (
                f"All pixels and FSQ codes are identical through frame {args.event_frame - 1}; "
                f"the intervention is applied immediately before rendering frame {args.event_frame}."
            ),
            "aggregation": "Per-frame aggregate perplexity is exp(mean visual-token NLL over matched scenes). Ratios are exp(mean paired NLL difference).",
        },
        "pre_event_max_abs_delta_nll": pre_event_max_abs_delta_nll,
        "event_summaries": summaries,
        "scene_rows": scene_rows,
        "generation_and_encoding_seconds": generation_seconds,
        "transformer_scoring_seconds": scoring_seconds,
        "artifacts": {
            "plot_png": str(plot_png),
            "plot_pdf": str(plot_pdf),
            "frame_csv": str(csv_path),
            "results": str(results_path),
            "codes": str(output_dir / "codes.npz"),
            "contact_sheet": str(contact_sheet),
        },
    }
    results_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
