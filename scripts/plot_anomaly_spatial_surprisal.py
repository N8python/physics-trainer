#!/usr/bin/env python3
"""Plot where anomaly-induced surprisal lands on the 8x8 FSQ token grid."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import mlx.core as mx
import numpy as np
from mlx_lm import load

from evaluate_collision_ppl import (
    FPS,
    FSQ_CODEBOOK_SIZE,
    PHYSICS_HZ,
    BallSpec,
    make_document,
    make_space,
    score_pair,
    sha256,
)
from evaluate_impossible_events import (
    ANOMALIES,
    LABELS,
    PLOT_COLORS,
    VARIANTS,
    farthest_corner,
)
from tinyworld.online_circles import IMAGE_SIZE


ANALYSIS_FRAMES = {
    "teleport": 32,
    "reverse": 33,
    "stop": 33,
    "color_change": 32,
    "disappear": 32,
    "appearance": 32,
}
RELATIVE_RADIUS = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--codes", type=Path, required=True)
    parser.add_argument("--anomaly-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--event-frame", type=int, default=32)
    return parser.parse_args()


def position_to_token(position_xy: tuple[float, float]) -> tuple[int, int]:
    """Convert Pymunk x/y-up pixels to latent row/column."""
    x, y_up = position_xy
    row = int(np.clip(math.floor((IMAGE_SIZE - y_up) / 32.0), 0, 7))
    column = int(np.clip(math.floor(x / 32.0), 0, 7))
    return row, column


def event_geometry(spec: BallSpec, event_frame: int) -> dict[str, list[tuple[int, int]]]:
    space, bodies = make_space([spec], collisions_enabled=True)
    for _frame in range(1, event_frame + 1):
        for _ in range(PHYSICS_HZ // FPS):
            space.step(1.0 / PHYSICS_HZ)
    body = bodies[0]
    position = np.asarray([float(body.position.x), float(body.position.y)])
    velocity = np.asarray([float(body.velocity.x), float(body.velocity.y)])
    control_next = position + velocity / FPS
    reverse_next = position - velocity / FPS
    destination = np.asarray(farthest_corner(tuple(position)))
    source = position_to_token(tuple(position))
    control_token_next = position_to_token(tuple(control_next))
    return {
        "teleport": [source, position_to_token(tuple(destination))],
        "reverse": [control_token_next, position_to_token(tuple(reverse_next))],
        "stop": [control_token_next, source],
        "color_change": [source],
        "disappear": [source],
        "appearance": [position_to_token(tuple(destination))],
        "teleport_departure": [source],
        "teleport_arrival": [position_to_token(tuple(destination))],
    }


def score_token_grids(model: object, codes: np.ndarray) -> np.ndarray:
    scenes = codes.shape[0]
    selected_frames = (32, 33)
    token_nll = np.empty((scenes, len(VARIANTS), len(selected_frames), 8, 8), dtype=np.float64)
    for scene_index in range(scenes):
        documents = np.stack([make_document(frame_codes) for frame_codes in codes[scene_index]])
        for start in range(0, len(VARIANTS), 2):
            stop = min(start + 2, len(VARIANTS))
            nll, _targets = score_pair(model, documents[start:stop])
            for local_index in range(stop - start):
                for slot, frame_index in enumerate(selected_frames):
                    token_start = 1 + frame_index * 65
                    token_nll[scene_index, start + local_index, slot] = nll[
                        local_index, token_start : token_start + 64
                    ].reshape(8, 8)
            print(
                json.dumps(
                    {
                        "event": "scored_spatial_batch",
                        "scene": scene_index + 1,
                        "total_scenes": scenes,
                        "variants": list(VARIANTS[start:stop]),
                    }
                ),
                flush=True,
            )
    return token_nll


def aligned_positive_distribution(
    delta: np.ndarray, foci: list[list[tuple[int, int]]], focus_slot: int = 0
) -> np.ndarray:
    size = 2 * RELATIVE_RADIUS + 1
    result = np.zeros((size, size), dtype=np.float64)
    valid_scenes = 0
    for scene_delta, scene_foci in zip(delta, foci):
        positive = np.clip(scene_delta, 0.0, None)
        total = float(positive.sum())
        if total <= 0.0:
            continue
        focus_row, focus_column = scene_foci[focus_slot]
        for row in range(8):
            for column in range(8):
                relative_row = row - focus_row + RELATIVE_RADIUS
                relative_column = column - focus_column + RELATIVE_RADIUS
                result[relative_row, relative_column] += positive[row, column] / total
        valid_scenes += 1
    if valid_scenes:
        result *= 100.0 / valid_scenes
    return result


def union_local_fraction(
    delta: np.ndarray, foci: list[list[tuple[int, int]]], neighborhood: int = 1
) -> float:
    fractions: list[float] = []
    for scene_delta, scene_foci in zip(delta, foci):
        positive = np.clip(scene_delta, 0.0, None)
        total = float(positive.sum())
        if total <= 0:
            continue
        mask = np.zeros((8, 8), dtype=bool)
        for focus_row, focus_column in scene_foci:
            row_start, row_stop = max(0, focus_row - neighborhood), min(8, focus_row + neighborhood + 1)
            col_start, col_stop = max(0, focus_column - neighborhood), min(8, focus_column + neighborhood + 1)
            mask[row_start:row_stop, col_start:col_stop] = True
        fractions.append(float(positive[mask].sum() / total))
    return float(np.mean(fractions)) if fractions else float("nan")


def style_grid(axis: plt.Axes) -> None:
    axis.set_xticks(range(8))
    axis.set_yticks(range(8))
    axis.set_xlabel("latent column →")
    axis.set_ylabel("latent row ↓")
    axis.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 8, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.6, alpha=0.5)
    axis.tick_params(which="minor", bottom=False, left=False)


def plot_absolute(mean_deltas: dict[str, np.ndarray], path: Path, scenes: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.1), constrained_layout=True)
    for axis, anomaly in zip(axes.flat, ANOMALIES):
        values = mean_deltas[anomaly]
        limit = max(float(np.max(np.abs(values))), 1e-6)
        image = axis.imshow(
            values,
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
            interpolation="nearest",
        )
        style_grid(axis)
        axis.set_title(
            f"{LABELS[anomaly]} · frame {ANALYSIS_FRAMES[anomaly]}\n"
            f"frame-average ΔNLL = {values.mean():.2f} nats",
            color=PLOT_COLORS[anomaly],
            fontweight="bold",
        )
        colorbar = fig.colorbar(image, ax=axis, shrink=0.78)
        colorbar.set_label("anomaly − control NLL (nats)")
    fig.suptitle(
        f"Absolute 8×8 FSQ-grid surprisal maps ({scenes} matched scenes)",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_aligned(
    aligned: dict[str, np.ndarray],
    local_fractions: dict[str, float],
    path: Path,
    scenes: int,
) -> None:
    maximum = max(float(values.max()) for values in aligned.values())
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
    for axis, anomaly in zip(axes.flat, ANOMALIES):
        values = aligned[anomaly]
        image = axis.imshow(
            values,
            cmap="magma",
            vmin=0.0,
            vmax=maximum,
            extent=(-7.5, 7.5, 7.5, -7.5),
            interpolation="nearest",
        )
        axis.scatter([0], [0], marker="+", s=130, linewidths=2.2, color="cyan")
        axis.set_xticks((-6, -3, 0, 3, 6))
        axis.set_yticks((-6, -3, 0, 3, 6))
        axis.set_xlabel("token columns from event")
        axis.set_ylabel("token rows from event")
        focus_note = "arrival-centered" if anomaly == "teleport" else "event-centered"
        axis.set_title(
            f"{LABELS[anomaly]} · {focus_note}\n"
            f"{100 * local_fractions[anomaly]:.1f}% within affected 3×3 region",
            color=PLOT_COLORS[anomaly],
            fontweight="bold",
        )
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82)
    colorbar.set_label("mean share of positive excess surprisal (%)")
    fig.suptitle(
        f"Object-aligned spatial distribution of anomaly surprisal ({scenes} scenes)",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_teleport_split(departure: np.ndarray, arrival: np.ndarray, path: Path) -> None:
    maximum = max(float(departure.max()), float(arrival.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
    for axis, values, title in zip(
        axes, (departure, arrival), ("Centered on departure", "Centered on arrival")
    ):
        image = axis.imshow(
            values,
            cmap="magma",
            vmin=0.0,
            vmax=maximum,
            extent=(-7.5, 7.5, 7.5, -7.5),
            interpolation="nearest",
        )
        axis.scatter([0], [0], marker="+", s=130, linewidths=2.2, color="cyan")
        axis.set_xticks((-6, -3, 0, 3, 6))
        axis.set_yticks((-6, -3, 0, 3, 6))
        axis.set_xlabel("relative latent column")
        axis.set_ylabel("relative latent row")
        axis.set_title(title, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82)
    colorbar.set_label("mean share of positive excess surprisal (%)")
    fig.suptitle("Teleport surprisal: disappearance at source and appearance at destination", fontsize=14)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    codes_path = args.codes.expanduser().resolve()
    anomaly_results_path = args.anomaly_results.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    codes = np.load(codes_path)["codes"]
    if codes.ndim != 5 or codes.shape[1:] != (len(VARIANTS), 64, 8, 8):
        raise ValueError(f"unexpected codes shape {codes.shape}")
    anomaly_results = json.loads(anomaly_results_path.read_text(encoding="utf-8"))
    if len(anomaly_results["scene_rows"]) != codes.shape[0]:
        raise ValueError("scene metadata and code counts differ")

    print(f"Loading transformer from {model_path}", flush=True)
    model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary {config['vocab_size']}")
    started = time.perf_counter()
    token_nll = score_token_grids(model, codes)
    scoring_seconds = time.perf_counter() - started
    np.savez_compressed(
        output_dir / "token_nll.npz",
        token_nll=token_nll,
        variants=np.asarray(VARIANTS),
        frames=np.asarray([32, 33]),
    )
    del model
    mx.clear_cache()

    geometries: list[dict[str, list[tuple[int, int]]]] = []
    for scene in anomaly_results["scene_rows"]:
        saved = scene["initial_spec"]
        spec = BallSpec(
            position=tuple(saved["position"]),
            velocity=tuple(saved["velocity"]),
            angular_velocity=float(saved["angular_velocity"]),
            color_index=int(saved["color_index"]),
        )
        geometries.append(event_geometry(spec, args.event_frame))

    mean_deltas: dict[str, np.ndarray] = {}
    aligned: dict[str, np.ndarray] = {}
    local_fractions: dict[str, float] = {}
    summaries: dict[str, dict[str, object]] = {}
    delta_by_anomaly: dict[str, np.ndarray] = {}
    for anomaly_index, anomaly in enumerate(ANOMALIES, start=1):
        frame_slot = 0 if ANALYSIS_FRAMES[anomaly] == 32 else 1
        delta = token_nll[:, anomaly_index, frame_slot] - token_nll[:, 0, frame_slot]
        delta_by_anomaly[anomaly] = delta
        mean_delta = delta.mean(axis=0)
        mean_deltas[anomaly] = mean_delta
        foci = [geometry[anomaly] for geometry in geometries]
        aligned[anomaly] = aligned_positive_distribution(
            delta,
            foci,
            focus_slot=(1 if anomaly == "teleport" else 0),
        )
        local_fraction = union_local_fraction(delta, foci)
        local_fractions[anomaly] = local_fraction
        flat_order = np.argsort(mean_delta.reshape(-1))[::-1][:5]
        summaries[anomaly] = {
            "label": LABELS[anomaly],
            "analysis_frame": ANALYSIS_FRAMES[anomaly],
            "analysis_time_seconds": ANALYSIS_FRAMES[anomaly] / FPS,
            "mean_frame_delta_nll_nats": float(mean_delta.mean()),
            "paired_ppl_ratio": float(math.exp(mean_delta.mean())),
            "mean_positive_excess_nll_per_token": float(np.clip(delta, 0.0, None).mean()),
            "positive_excess_within_affected_3x3_fraction": local_fraction,
            "top_absolute_grid_cells": [
                {
                    "row": int(index // 8),
                    "column": int(index % 8),
                    "mean_delta_nll_nats": float(mean_delta.reshape(-1)[index]),
                }
                for index in flat_order
            ],
        }

    absolute_path = output_dir / "absolute_grid_surprisal.png"
    aligned_path = output_dir / "event_aligned_surprisal.png"
    teleport_path = output_dir / "teleport_departure_arrival.png"
    plot_absolute(mean_deltas, absolute_path, codes.shape[0])
    plot_aligned(aligned, local_fractions, aligned_path, codes.shape[0])
    teleport_delta = delta_by_anomaly["teleport"]
    teleport_departure = aligned_positive_distribution(
        teleport_delta, [geometry["teleport_departure"] for geometry in geometries]
    )
    teleport_arrival = aligned_positive_distribution(
        teleport_delta, [geometry["teleport_arrival"] for geometry in geometries]
    )
    center = RELATIVE_RADIUS
    summaries["teleport"]["positive_excess_within_departure_3x3_fraction"] = float(
        teleport_departure[center - 1 : center + 2, center - 1 : center + 2].sum()
        / 100.0
    )
    summaries["teleport"]["positive_excess_within_arrival_3x3_fraction"] = float(
        teleport_arrival[center - 1 : center + 2, center - 1 : center + 2].sum()
        / 100.0
    )
    plot_teleport_split(teleport_departure, teleport_arrival, teleport_path)

    result_path = output_dir / "results.json"
    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "source_codes": str(codes_path),
        "source_anomaly_results": str(anomaly_results_path),
        "matched_scenes": int(codes.shape[0]),
        "method": {
            "absolute": "mean paired anomaly-minus-control visual-token NLL at the first visually affected frame",
            "aligned": "per-scene positive excess NLL normalized to 100%, translated so the affected object token is at the center, then averaged",
            "local_region": "union of 3x3 latent-token neighborhoods around source/destination positions as applicable",
            "causal_caveat": "tokens within each frame are teacher-forced in raster order, so later spatial tokens are conditioned on earlier anomalous tokens",
        },
        "anomalies": summaries,
        "scoring_seconds": scoring_seconds,
        "artifacts": {
            "absolute_grid_plot": str(absolute_path),
            "event_aligned_plot": str(aligned_path),
            "teleport_split_plot": str(teleport_path),
            "token_nll": str(output_dir / "token_nll.npz"),
            "results": str(result_path),
        },
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
