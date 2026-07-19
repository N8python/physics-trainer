#!/usr/bin/env python3
"""Track peak matched-scene anomaly PPL ratios across training checkpoints."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
from mlx_lm import load

from evaluate_collision_ppl import FRAMES, make_document, score_pair
from evaluate_impossible_events import ANOMALIES, LABELS, PLOT_COLORS, VARIANTS


FPS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--codes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-batch-size", type=int, default=2)
    parser.add_argument(
        "--reuse-final-results",
        type=Path,
        help="Optional prior evaluator directory whose frame_perplexity.csv can replace rescoring its checkpoint.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_checkpoints(root: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for model_path in root.glob("step_*/hf/model.safetensors"):
        match = re.fullmatch(r"step_(\d+)", model_path.parent.parent.name)
        if match:
            found.append((int(match.group(1)), model_path.parent))
    found.sort()
    if not found:
        raise FileNotFoundError(f"no step_*/hf/model.safetensors checkpoints under {root}")
    return found


def make_documents(codes: np.ndarray) -> np.ndarray:
    if codes.ndim != 5 or codes.shape[1:] != (len(VARIANTS), FRAMES, 8, 8):
        raise ValueError(
            f"expected codes shaped (scenes, {len(VARIANTS)}, {FRAMES}, 8, 8), got {codes.shape}"
        )
    documents = np.empty(
        (codes.shape[0], len(VARIANTS), 4162), dtype=np.int32
    )
    for scene_index in range(codes.shape[0]):
        for variant_index in range(len(VARIANTS)):
            documents[scene_index, variant_index] = make_document(
                codes[scene_index, variant_index]
            )
    return documents


def score_checkpoint(
    model_path: Path,
    documents: np.ndarray,
    score_batch_size: int,
) -> np.ndarray:
    print(f"Loading checkpoint {model_path}", flush=True)
    model, _tokenizer, _config = load(str(model_path), return_config=True, lazy=False)
    scene_count = documents.shape[0]
    frame_mean_nll = np.empty(
        (scene_count, len(VARIANTS), FRAMES), dtype=np.float64
    )
    started = time.perf_counter()
    for scene_index in range(scene_count):
        for start in range(0, len(VARIANTS), score_batch_size):
            stop = min(start + score_batch_size, len(VARIANTS))
            nll, _targets = score_pair(model, documents[scene_index, start:stop])
            for local_index in range(stop - start):
                for frame_index in range(FRAMES):
                    token_start = 1 + frame_index * 65
                    token_stop = token_start + 64
                    frame_mean_nll[
                        scene_index, start + local_index, frame_index
                    ] = nll[local_index, token_start:token_stop].mean()
        if (scene_index + 1) % 5 == 0 or scene_index + 1 == scene_count:
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "event": "checkpoint_scoring",
                        "checkpoint": str(model_path),
                        "scenes_complete": scene_index + 1,
                        "scenes_total": scene_count,
                        "elapsed_seconds": round(elapsed, 2),
                    }
                ),
                flush=True,
            )
    del model
    mx.clear_cache()
    gc.collect()
    return frame_mean_nll


def log_ratio_curves(frame_mean_nll: np.ndarray) -> np.ndarray:
    if frame_mean_nll.ndim != 3 or frame_mean_nll.shape[1:] != (
        len(VARIANTS),
        FRAMES,
    ):
        raise ValueError(f"unexpected NLL shape {frame_mean_nll.shape}")
    paired_delta = frame_mean_nll[:, 1:, :] - frame_mean_nll[:, 0:1, :]
    return paired_delta.mean(axis=0)


def load_reused_curves(results_dir: Path) -> tuple[int, np.ndarray, dict[str, object]]:
    result = json.loads((results_dir / "results.json").read_text())
    csv_path = results_dir / "frame_perplexity.csv"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != FRAMES:
        raise ValueError(f"expected {FRAMES} rows in {csv_path}, got {len(rows)}")
    curves = np.empty((len(ANOMALIES), FRAMES), dtype=np.float64)
    for anomaly_index, variant in enumerate(ANOMALIES):
        ratios = np.asarray(
            [float(row[f"{variant}_over_control_ppl_ratio"]) for row in rows]
        )
        curves[anomaly_index] = np.log(ratios)
    model_path = Path(result["model"])
    match = re.search(r"step_(\d+)", str(model_path))
    if not match:
        raise ValueError(f"could not infer checkpoint step from {model_path}")
    return int(match.group(1)), curves, result


def write_plot(
    steps: np.ndarray,
    peak_log_ratios: np.ndarray,
    output_png: Path,
    output_pdf: Path,
    scene_count: int,
) -> None:
    ratios = np.exp(peak_log_ratios)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 150,
        }
    )
    figure, axis = plt.subplots(figsize=(11.5, 6.2), constrained_layout=True)
    for anomaly_index, variant in enumerate(ANOMALIES):
        axis.plot(
            steps,
            ratios[:, anomaly_index],
            marker="o",
            markersize=5,
            linewidth=2.2,
            color=PLOT_COLORS[variant],
            label=LABELS[variant],
        )
    axis.axhline(1.0, color="#111111", linewidth=1.1, linestyle=":")
    axis.set_yscale("log")
    axis.set_xlabel("Training checkpoint step")
    axis.set_ylabel("Peak anomaly / matched-control PPL ratio (log scale)")
    figure.suptitle("Peak anomaly / matched-control PPL ratio across training")
    axis.set_title(
        f"Maximum over each frame-wise geometric-mean curve · {scene_count} matched scenes",
        color="#475569",
        fontsize=9.5,
        pad=8,
    )
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(ncol=2, loc="best", frameon=False)
    axis.set_xticks(steps)
    tick_labels = []
    for step in steps:
        nearest_thousand = round(int(step) / 1000) * 1000
        if abs(int(step) - nearest_thousand) <= 50:
            tick_labels.append(f"{nearest_thousand // 1000}k")
        else:
            tick_labels.append(f"{int(step):,}")
    axis.set_xticklabels(tick_labels)
    figure.savefig(output_png, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.score_batch_size < 1:
        raise ValueError("--score-batch-size must be positive")
    checkpoints_root = args.checkpoints_root.expanduser().resolve()
    codes_path = args.codes.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = discover_checkpoints(checkpoints_root)
    codes = np.load(codes_path)["codes"]
    documents = make_documents(codes)
    scene_count = codes.shape[0]
    print(
        json.dumps(
            {
                "event": "setup",
                "checkpoints": [step for step, _path in checkpoints],
                "matched_scenes": scene_count,
                "documents_per_checkpoint": int(scene_count * len(VARIANTS)),
            }
        ),
        flush=True,
    )

    reused_step: int | None = None
    reused_curves: np.ndarray | None = None
    reused_result: dict[str, object] | None = None
    if args.reuse_final_results is not None:
        reused_step, reused_curves, reused_result = load_reused_curves(
            args.reuse_final_results.expanduser().resolve()
        )
        print(f"Reusing saved matched-scene ratios for step {reused_step}", flush=True)

    steps: list[int] = []
    model_paths: list[str] = []
    model_hashes: list[str] = []
    scoring_seconds: list[float] = []
    curves: list[np.ndarray] = []
    for checkpoint_index, (step, model_dir) in enumerate(checkpoints, start=1):
        model_file = model_dir / "model.safetensors"
        print(
            f"Checkpoint {checkpoint_index}/{len(checkpoints)}: step {step}",
            flush=True,
        )
        started = time.perf_counter()
        if reused_step == step:
            assert reused_curves is not None
            checkpoint_curves = reused_curves
            elapsed = 0.0
        else:
            frame_mean_nll = score_checkpoint(
                model_dir, documents, args.score_batch_size
            )
            checkpoint_curves = log_ratio_curves(frame_mean_nll)
            elapsed = time.perf_counter() - started
        steps.append(step)
        model_paths.append(str(model_dir))
        model_hashes.append(sha256(model_file))
        scoring_seconds.append(elapsed)
        curves.append(checkpoint_curves)
        checkpoint_peak = checkpoint_curves.max(axis=1)
        print(
            json.dumps(
                {
                    "event": "checkpoint_complete",
                    "step": step,
                    "seconds": round(elapsed, 3),
                    "peak_ratios": {
                        variant: float(math.exp(checkpoint_peak[index]))
                        for index, variant in enumerate(ANOMALIES)
                    },
                }
            ),
            flush=True,
        )

    step_array = np.asarray(steps, dtype=np.int64)
    log_ratio_array = np.stack(curves)
    peak_log_ratios = log_ratio_array.max(axis=2)
    peak_frames = log_ratio_array.argmax(axis=2)
    np.savez_compressed(
        output_dir / "per_frame_log_ratio_curves.npz",
        steps=step_array,
        variants=np.asarray(ANOMALIES),
        log_ratio_curves=log_ratio_array,
        peak_log_ratios=peak_log_ratios,
        peak_frames=peak_frames,
    )

    csv_path = output_dir / "peak_ratios.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "checkpoint_step",
                "anomaly",
                "label",
                "peak_ppl_ratio",
                "peak_log_ratio_nats",
                "peak_log10_ratio",
                "peak_frame",
                "peak_time_seconds",
            ),
        )
        writer.writeheader()
        for checkpoint_index, step in enumerate(steps):
            for anomaly_index, variant in enumerate(ANOMALIES):
                log_ratio = float(peak_log_ratios[checkpoint_index, anomaly_index])
                peak_frame = int(peak_frames[checkpoint_index, anomaly_index])
                writer.writerow(
                    {
                        "checkpoint_step": step,
                        "anomaly": variant,
                        "label": LABELS[variant],
                        "peak_ppl_ratio": math.exp(log_ratio),
                        "peak_log_ratio_nats": log_ratio,
                        "peak_log10_ratio": log_ratio / math.log(10.0),
                        "peak_frame": peak_frame,
                        "peak_time_seconds": peak_frame / FPS,
                    }
                )

    plot_png = output_dir / "anomaly_emergence_peak_ratio.png"
    plot_pdf = output_dir / "anomaly_emergence_peak_ratio.pdf"
    write_plot(
        step_array,
        peak_log_ratios,
        plot_png,
        plot_pdf,
        scene_count,
    )
    summary = {
        "artifact": "matched_scene_anomaly_detection_emergence",
        "checkpoints": [
            {
                "step": step,
                "model": model_paths[index],
                "model_sha256": model_hashes[index],
                "scoring_seconds": scoring_seconds[index],
            }
            for index, step in enumerate(steps)
        ],
        "matched_codes": str(codes_path),
        "matched_codes_sha256": sha256(codes_path),
        "matched_scenes": scene_count,
        "variants": list(ANOMALIES),
        "metric": (
            "For each checkpoint, anomaly, and frame: exp(mean_scene(frame_mean_nll_anomaly "
            "- frame_mean_nll_control)); report the maximum over all 64 frames."
        ),
        "reused_prior_result": (
            None
            if reused_result is None
            else {
                "step": reused_step,
                "results_directory": str(args.reuse_final_results.expanduser().resolve()),
                "model_sha256": reused_result.get("model_sha256"),
            }
        ),
        "artifacts": {
            "plot_png": str(plot_png),
            "plot_pdf": str(plot_pdf),
            "peak_ratios_csv": str(csv_path),
            "per_frame_log_ratio_curves": str(
                output_dir / "per_frame_log_ratio_curves.npz"
            ),
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "done", **summary["artifacts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
