#!/usr/bin/env python3
"""Compare first-frame PPL for distinct-color and repeated-color ball scenes."""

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
import numpy as np
import torch
from mlx_lm import load
from PIL import Image, ImageDraw, ImageFont

from evaluate_collision_ppl import (
    BOS_TOKEN_ID,
    FRAME_START_TOKEN_ID,
    FSQ_CODEBOOK_SIZE,
    RADIUS,
    encode_frames,
    load_autoencoder,
    place_centers,
    score_pair,
    sha256,
    splitmix64,
)
from tinyworld.online_circles import COLORS, COLOR_NAMES
from tinyworld.online_physics_circles import SubpixelCircleRenderer


BALL_COUNTS = (2, 3, 4, 5, 6)
VARIANTS = ("distinct_colors", "identical_colors")
TOKENS_PER_FRAME = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs-per-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def scene_rng(seed: int, ball_count: int, pair_index: int) -> random.Random:
    stream = splitmix64(splitmix64(seed ^ ball_count) ^ pair_index)
    return random.Random(stream)


def paired_color_assignments(
    rng: random.Random,
    ball_count: int,
    shared_color: int,
) -> tuple[list[int], list[int]]:
    other_colors = [index for index in range(len(COLORS)) if index != shared_color]
    distinct = [shared_color, *rng.sample(other_colors, ball_count - 1)]
    rng.shuffle(distinct)
    return distinct, [shared_color] * ball_count


def make_starting_frame_documents(codes: np.ndarray) -> np.ndarray:
    if codes.ndim != 3 or codes.shape[1:] != (8, 8):
        raise ValueError(f"expected codes shaped (images, 8, 8), got {codes.shape}")
    documents = np.empty((codes.shape[0], TOKENS_PER_FRAME + 2), dtype=np.int32)
    documents[:, 0] = BOS_TOKEN_ID
    documents[:, 1] = FRAME_START_TOKEN_ID
    documents[:, 2:] = codes.reshape(codes.shape[0], TOKENS_PER_FRAME)
    return documents


def score_starting_frames(
    model: object,
    documents: np.ndarray,
    batch_size: int,
    ball_count: int,
) -> np.ndarray:
    means: list[np.ndarray] = []
    for start in range(0, documents.shape[0], batch_size):
        stop = min(start + batch_size, documents.shape[0])
        nll, targets = score_pair(model, documents[start:stop])
        if not np.all(targets[:, 1:] < FSQ_CODEBOOK_SIZE):
            raise RuntimeError("unexpected target alignment in starting frame")
        means.append(nll[:, 1:].mean(axis=1))
        pairs_complete = min(stop // len(VARIANTS), documents.shape[0] // len(VARIANTS))
        if stop == documents.shape[0] or pairs_complete % 20 == 0:
            print(
                json.dumps(
                    {
                        "event": "scoring",
                        "ball_count": ball_count,
                        "pairs_complete": pairs_complete,
                        "pairs_total": documents.shape[0] // len(VARIANTS),
                    }
                ),
                flush=True,
            )
    return np.concatenate(means)


def bootstrap_ratio_ci(
    paired_delta_nll: np.ndarray,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    draws = rng.integers(
        0,
        paired_delta_nll.size,
        size=(samples, paired_delta_nll.size),
    )
    bootstrap_ratios = np.exp(paired_delta_nll[draws].mean(axis=1))
    low, high = np.quantile(bootstrap_ratios, (0.025, 0.975))
    return float(low), float(high)


def write_preview(previews: dict[int, tuple[torch.Tensor, torch.Tensor]], path: Path) -> None:
    image_size = 256
    label_width = 90
    header_height = 34
    canvas = Image.new(
        "RGB",
        (label_width + 2 * image_size, header_height + len(BALL_COUNTS) * image_size),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((label_width + 8, 10), "Distinct colors", fill="black", font=font)
    draw.text(
        (label_width + image_size + 8, 10),
        "Identical colors",
        fill="black",
        font=font,
    )
    for row, ball_count in enumerate(BALL_COUNTS):
        top = header_height + row * image_size
        draw.text((12, top + image_size // 2), f"N = {ball_count}", fill="black", font=font)
        for column, frame in enumerate(previews[ball_count]):
            array = frame.permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray(array), (label_width + column * image_size, top))
    canvas.save(path)


def write_plot(rows: list[dict[str, object]], output_png: Path, output_pdf: Path) -> None:
    counts = np.asarray([int(row["ball_count"]) for row in rows])
    ratios = np.asarray([float(row["identical_over_distinct_ppl_ratio"]) for row in rows])
    lows = np.asarray([float(row["bootstrap_95ci_low"]) for row in rows])
    highs = np.asarray([float(row["bootstrap_95ci_high"]) for row in rows])

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "figure.dpi": 160,
        }
    )
    figure, axis = plt.subplots(figsize=(8.4, 5.5), constrained_layout=True)
    axis.errorbar(
        counts,
        ratios,
        yerr=np.vstack((ratios - lows, highs - ratios)),
        color="#7c3aed",
        marker="o",
        markersize=7,
        linewidth=2.4,
        capsize=5,
        label="Geometric-mean PPL ratio ± bootstrap 95% CI",
    )
    axis.axhline(1.0, color="#111827", linestyle=":", linewidth=1.3)
    axis.set_yscale("log")
    axis.set_xticks(counts)
    axis.set_xlabel("Number of balls in the starting frame (N)")
    axis.set_ylabel("Identical-color / distinct-color PPL ratio (log scale)")
    figure.suptitle("Starting-frame likelihood penalty for repeated ball colors", fontsize=15)
    axis.set_title(
        f"Matched positions · {int(rows[0]['pairs'])} pairs per N · final 10k checkpoint",
        color="#475569",
        fontsize=9.5,
        pad=8,
    )
    axis.set_ylim(bottom=min(0.85, float(lows.min()) / 1.15), top=float(highs.max()) * 1.22)
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(loc="best", frameon=False)
    for x_value, ratio, high in zip(counts, ratios, highs):
        axis.annotate(
            f"{ratio:.3g}×",
            (x_value, high),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color="#4c1d95",
            fontsize=9,
        )
    figure.savefig(output_png, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.pairs_per_count < 1:
        raise ValueError("--pairs-per-count must be positive")
    if args.encode_batch_size < 1 or args.score_batch_size < 1:
        raise ValueError("batch sizes must be positive")
    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")

    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    renderer = SubpixelCircleRenderer(radius=RADIUS)

    print(f"Loading FSQ encoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    all_codes = np.empty(
        (len(BALL_COUNTS), args.pairs_per_count, len(VARIANTS), 8, 8),
        dtype=np.int32,
    )
    scene_rows: list[dict[str, object]] = []
    previews: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    generation_started = time.perf_counter()
    for count_index, ball_count in enumerate(BALL_COUNTS):
        frames: list[torch.Tensor] = []
        for pair_index in range(args.pairs_per_count):
            rng = scene_rng(args.seed, ball_count, pair_index)
            centers = place_centers(rng, ball_count)
            # Cycling the shared color exactly balances the palette whenever the
            # number of pairs is divisible by six.
            shared_color = (args.seed + ball_count + pair_index) % len(COLORS)
            distinct_colors, identical_colors = paired_color_assignments(
                rng, ball_count, shared_color
            )
            distinct_frame = renderer.render(centers, distinct_colors, y_up=True)
            identical_frame = renderer.render(centers, identical_colors, y_up=True)
            frames.extend((distinct_frame, identical_frame))
            scene_rows.append(
                {
                    "ball_count": ball_count,
                    "pair_index": pair_index,
                    "centers_xy": centers,
                    "distinct_colors": [COLOR_NAMES[index] for index in distinct_colors],
                    "identical_color": COLOR_NAMES[shared_color],
                }
            )
            if pair_index == 0:
                previews[ball_count] = (distinct_frame, identical_frame)
        encoded = encode_frames(
            autoencoder,
            torch.stack(frames),
            device,
            args.encode_batch_size,
        ).reshape(args.pairs_per_count, len(VARIANTS), 8, 8)
        all_codes[count_index] = encoded
        print(
            json.dumps(
                {
                    "event": "encoded_count",
                    "ball_count": ball_count,
                    "pairs": args.pairs_per_count,
                    "frames": len(frames),
                }
            ),
            flush=True,
        )

    np.savez_compressed(
        output_dir / "paired_starting_frame_codes.npz",
        codes=all_codes,
        ball_counts=np.asarray(BALL_COUNTS),
        variants=np.asarray(VARIANTS),
    )
    write_preview(previews, output_dir / "matched_starting_frame_preview.png")
    generation_seconds = time.perf_counter() - generation_started
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    transformer, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")

    result_rows: list[dict[str, object]] = []
    per_scene_rows: list[dict[str, object]] = []
    scoring_started = time.perf_counter()
    bootstrap_rng = np.random.default_rng(args.seed ^ 0xC010A)
    for count_index, ball_count in enumerate(BALL_COUNTS):
        flattened_codes = all_codes[count_index].reshape(-1, 8, 8)
        documents = make_starting_frame_documents(flattened_codes)
        frame_mean_nll = score_starting_frames(
            transformer,
            documents,
            args.score_batch_size,
            ball_count,
        ).reshape(args.pairs_per_count, len(VARIANTS))
        paired_delta = frame_mean_nll[:, 1] - frame_mean_nll[:, 0]
        ratio = float(math.exp(paired_delta.mean()))
        ci_low, ci_high = bootstrap_ratio_ci(
            paired_delta,
            args.bootstrap_samples,
            bootstrap_rng,
        )
        row: dict[str, object] = {
            "ball_count": ball_count,
            "pairs": args.pairs_per_count,
            "distinct_color_geometric_mean_ppl": float(
                math.exp(frame_mean_nll[:, 0].mean())
            ),
            "identical_color_geometric_mean_ppl": float(
                math.exp(frame_mean_nll[:, 1].mean())
            ),
            "identical_minus_distinct_mean_nll": float(paired_delta.mean()),
            "identical_over_distinct_ppl_ratio": ratio,
            "bootstrap_95ci_low": ci_low,
            "bootstrap_95ci_high": ci_high,
            "identical_higher_ppl_fraction": float((paired_delta > 0).mean()),
            "arithmetic_mean_scene_ratio": float(np.exp(paired_delta).mean()),
            "median_scene_ratio": float(np.median(np.exp(paired_delta))),
        }
        result_rows.append(row)
        for pair_index in range(args.pairs_per_count):
            per_scene_rows.append(
                {
                    "ball_count": ball_count,
                    "pair_index": pair_index,
                    "distinct_color_mean_nll": float(frame_mean_nll[pair_index, 0]),
                    "identical_color_mean_nll": float(frame_mean_nll[pair_index, 1]),
                    "identical_minus_distinct_nll": float(paired_delta[pair_index]),
                    "identical_over_distinct_ppl_ratio": float(
                        math.exp(paired_delta[pair_index])
                    ),
                }
            )
        print(json.dumps({"event": "count_complete", **row}), flush=True)

    result_csv = output_dir / "starting_frame_color_ppl_ratio.csv"
    with result_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_rows[0].keys())
        writer.writeheader()
        writer.writerows(result_rows)
    per_scene_csv = output_dir / "per_scene_starting_frame_ppl.csv"
    with per_scene_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_scene_rows[0].keys())
        writer.writeheader()
        writer.writerows(per_scene_rows)

    metadata_path = output_dir / "matched_scene_metadata.json"
    metadata_path.write_text(json.dumps(scene_rows, indent=2) + "\n", encoding="utf-8")
    plot_png = output_dir / "starting_frame_color_ppl_ratio.png"
    plot_pdf = output_dir / "starting_frame_color_ppl_ratio.pdf"
    write_plot(result_rows, plot_png, plot_pdf)

    result = {
        "artifact": "starting_frame_distinct_vs_identical_color_ppl",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "ball_counts": list(BALL_COUNTS),
        "pairs_per_count": args.pairs_per_count,
        "seed": args.seed,
        "paired_design": (
            "Within each pair, the two first frames have identical ball centers and rendering. "
            "The in-distribution frame assigns N unique colors sampled without replacement; "
            "the counterfactual assigns one palette-balanced color to all N balls."
        ),
        "metric": (
            "For each N, exp(mean_pair(first_frame_mean_nll_identical - "
            "first_frame_mean_nll_distinct)); each frame mean covers its 64 FSQ tokens."
        ),
        "results": result_rows,
        "generation_and_encoding_seconds": generation_seconds,
        "transformer_scoring_seconds": time.perf_counter() - scoring_started,
        "artifacts": {
            "plot_png": str(plot_png),
            "plot_pdf": str(plot_pdf),
            "summary_csv": str(result_csv),
            "per_scene_csv": str(per_scene_csv),
            "paired_codes": str(output_dir / "paired_starting_frame_codes.npz"),
            "preview": str(output_dir / "matched_starting_frame_preview.png"),
            "scene_metadata": str(metadata_path),
        },
    }
    results_json = output_dir / "results.json"
    results_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "done", **result["artifacts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
