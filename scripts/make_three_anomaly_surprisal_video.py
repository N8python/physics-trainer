#!/usr/bin/env python3
"""Make a 1x3 video of impossible events with animated frame-PPL plots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from PIL import Image, ImageDraw

from evaluate_collision_ppl import (
    FPS,
    FRAMES,
    FSQ_CODEBOOK_SIZE,
    PHYSICS_HZ,
    RADIUS,
    BallSpec,
    encode_frames,
    load_autoencoder,
    make_document,
    make_space,
    score_pair,
)
from evaluate_impossible_events import add_ball, farthest_corner
from make_control_surprisal_video import load_font
from tinyworld.online_circles import COLOR_NAMES
from tinyworld.online_physics_circles import SubpixelCircleRenderer


VARIANTS = ("control", "color_change", "appearance", "teleport")
DISPLAY_VARIANTS = VARIANTS[1:]
LABELS = {
    "color_change": "Sudden color change",
    "appearance": "Spontaneous generation",
    "teleport": "Teleportation",
}
DETAILS = {
    "color_change": ("blue → red", "same moving ball"),
    "appearance": ("second ball appears", "red · 56 px/s"),
    "teleport": ("instant position jump", "velocity preserved"),
}
PANEL_SIZE = 768
SCENE_SIZE = 416
SCENE_TOP = 52
PLOT_TOP = 468
PLOT_HEIGHT = PANEL_SIZE - PLOT_TOP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--event-seconds", type=float, default=4.0)
    parser.add_argument("--speed", type=float, default=56.0)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def event_frame_from_seconds(seconds: float) -> int:
    frame_float = seconds * FPS
    frame = round(frame_float)
    if not math.isclose(frame_float, frame, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("event time must fall exactly on an 8 FPS frame boundary")
    if not 1 <= frame < FRAMES:
        raise ValueError(f"event frame must be in [1, {FRAMES - 1}]")
    return frame


def make_spec(speed: float) -> BallSpec:
    if not 38.0 <= speed <= 72.0:
        raise ValueError("speed must be within the trained 38–72 px/s range")
    return BallSpec(
        position=(32.0, 128.0),
        velocity=(speed, 0.0),
        angular_velocity=1.0,
        color_index=COLOR_NAMES.index("blue"),
    )


def simulate_variant(
    spec: BallSpec,
    variant: str,
    event_frame: int,
    renderer: SubpixelCircleRenderer,
) -> tuple[torch.Tensor, np.ndarray, list[list[str]]]:
    space, bodies = make_space([spec], collisions_enabled=True)
    color_indices = [spec.color_index]
    substeps = PHYSICS_HZ // FPS
    frames: list[torch.Tensor] = []
    positions: list[list[list[float]]] = []
    colors: list[list[str]] = []

    for frame_index in range(FRAMES):
        if frame_index:
            for _ in range(substeps):
                space.step(1.0 / PHYSICS_HZ)
        if frame_index == event_frame:
            first = bodies[0]
            current = (float(first.position.x), float(first.position.y))
            if variant == "color_change":
                color_indices[0] = COLOR_NAMES.index("red")
            elif variant == "appearance":
                new_position = farthest_corner(current)
                toward_center = np.asarray((128.0, 128.0)) - np.asarray(new_position)
                toward_center /= np.linalg.norm(toward_center)
                new_body = add_ball(
                    space,
                    new_position,
                    tuple(toward_center * np.linalg.norm(spec.velocity)),
                    1.0,
                )
                bodies.append(new_body)
                color_indices.append(COLOR_NAMES.index("red"))
            elif variant == "teleport":
                first.position = farthest_corner(current)
            elif variant != "control":
                raise ValueError(f"unknown variant {variant}")

        frame_positions = [
            (float(body.position.x), float(body.position.y)) for body in bodies
        ]
        frames.append(renderer.render(frame_positions, color_indices, y_up=True))
        positions.append([[x, y] for x, y in frame_positions])
        colors.append([COLOR_NAMES[index] for index in color_indices])
    return torch.stack(frames), np.asarray(positions, dtype=object), colors


def encode_and_score(
    frames_by_variant: dict[str, torch.Tensor],
    model_path: Path,
    fsq_checkpoint: Path,
    encode_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ encoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    started = time.perf_counter()
    codes = encode_frames(
        autoencoder,
        torch.cat([frames_by_variant[name] for name in VARIANTS]),
        device,
        encode_batch_size,
    ).reshape(len(VARIANTS), FRAMES, 8, 8)
    encoding_seconds = time.perf_counter() - started
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")
    token_nll = np.empty((len(VARIANTS), 4161), dtype=np.float64)
    frame_mean_nll = np.empty((len(VARIANTS), FRAMES), dtype=np.float64)
    started = time.perf_counter()
    for variant_index, variant in enumerate(VARIANTS):
        document = make_document(codes[variant_index])
        nll, targets = score_pair(model, document[None, :])
        token_nll[variant_index] = nll[0]
        for frame_index in range(FRAMES):
            start = 1 + frame_index * 65
            stop = start + 64
            if not np.all(targets[0, start:stop] < FSQ_CODEBOOK_SIZE):
                raise RuntimeError("frame slice includes a non-visual target")
            frame_mean_nll[variant_index, frame_index] = nll[0, start:stop].mean()
        print(f"Scored {variant}", flush=True)
    scoring_seconds = time.perf_counter() - started
    del model
    mx.clear_cache()
    return codes, token_nll, frame_mean_nll, encoding_seconds, scoring_seconds


def save_raw_frames(
    frames_by_variant: dict[str, torch.Tensor], output_dir: Path
) -> dict[str, np.ndarray]:
    arrays_by_variant: dict[str, np.ndarray] = {}
    for variant in DISPLAY_VARIANTS:
        directory = output_dir / "raw_frames" / variant
        directory.mkdir(parents=True, exist_ok=True)
        arrays = frames_by_variant[variant].permute(0, 2, 3, 1).numpy()
        arrays_by_variant[variant] = arrays
        for frame_index, array in enumerate(arrays):
            Image.fromarray(array).save(
                directory / f"frame_{frame_index:03d}.png", compress_level=1
            )
    return arrays_by_variant


def render_plot_frames(
    frame_ppl: np.ndarray,
    event_frame: int,
    output_dir: Path,
) -> dict[str, Path]:
    times = np.arange(FRAMES, dtype=np.float64) / FPS
    selected = frame_ppl[1:]
    lower = max(0.8, float(selected.min()) * 0.78)
    upper = float(selected.max()) * 1.35
    plot_dirs: dict[str, Path] = {}
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
        }
    )

    for variant_index, variant in enumerate(DISPLAY_VARIANTS, start=1):
        plot_dir = output_dir / "plot_frames" / variant
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_dirs[variant] = plot_dir
        values = frame_ppl[variant_index]
        figure = plt.figure(
            figsize=(PANEL_SIZE / 100, PLOT_HEIGHT / 100),
            dpi=100,
            facecolor="#f8fafc",
        )
        axis = figure.add_axes((0.105, 0.20, 0.86, 0.63), facecolor="#f8fafc")
        axis.set_yscale("log")
        axis.set_xlim(0.0, FRAMES / FPS)
        axis.set_ylim(lower, upper)
        axis.set_xticks(np.arange(0, FRAMES / FPS + 0.1, 1.0))
        axis.set_xlabel("Time (seconds)", color="#334155")
        axis.set_ylabel("Per-frame PPL (log scale)", color="#334155")
        axis.set_title(
            "PPL = exp(mean NLL over 64 visual tokens)",
            loc="left",
            fontsize=13,
            color="#0f172a",
            pad=12,
        )
        axis.grid(True, which="both", color="#cbd5e1", alpha=0.65, linewidth=0.8)
        axis.tick_params(colors="#475569")
        for spine in axis.spines.values():
            spine.set_color("#94a3b8")
        line, = axis.plot([], [], color="#2563eb", linewidth=2.8, zorder=3)
        marker, = axis.plot([], [], "o", color="#f97316", markersize=7, zorder=5)
        cursor = axis.axvline(0.0, color="#f97316", linewidth=1.2, alpha=0.72, zorder=2)
        event_time = event_frame / FPS
        axis.axvline(
            event_time,
            color="#dc2626",
            linewidth=1.8,
            linestyle="--",
            alpha=0.9,
            zorder=2,
        )
        axis.text(
            event_time + 0.08,
            0.98,
            f"event\n{event_time:.3f} s",
            transform=axis.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color="#b91c1c",
        )
        value_text = axis.text(
            0.985,
            1.06,
            "",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#c2410c",
        )
        for frame_index in range(FRAMES):
            visible = slice(0, frame_index + 1)
            line.set_data(times[visible], values[visible])
            marker.set_data([times[frame_index]], [values[frame_index]])
            cursor.set_xdata([times[frame_index], times[frame_index]])
            value_text.set_text(
                f"frame {frame_index + 1}/64  ·  PPL {format_ppl(values[frame_index])}"
            )
            figure.savefig(
                plot_dir / f"frame_{frame_index:03d}.png",
                dpi=100,
                facecolor=figure.get_facecolor(),
            )
        plt.close(figure)
        print(f"Rendered plot frames for {variant}", flush=True)
    return plot_dirs


def format_ppl(value: float) -> str:
    return f"{value:.3f}" if value < 10_000 else f"{value:.3e}"


def render_panels(
    arrays_by_variant: dict[str, np.ndarray],
    frame_ppl: np.ndarray,
    event_frame: int,
    plot_dirs: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    panel_dirs: dict[str, Path] = {}
    title_font = load_font(20, bold=True)
    status_font = load_font(14)
    eyebrow_font = load_font(12, bold=True)
    detail_font = load_font(15)
    small_font = load_font(12)
    scene_left = (PANEL_SIZE - SCENE_SIZE) // 2

    for variant_index, variant in enumerate(DISPLAY_VARIANTS, start=1):
        panel_dir = output_dir / "panel_frames" / variant
        panel_dir.mkdir(parents=True, exist_ok=True)
        panel_dirs[variant] = panel_dir
        detail, subdetail = DETAILS[variant]
        for frame_index, raw_array in enumerate(arrays_by_variant[variant]):
            canvas = Image.new("RGB", (PANEL_SIZE, PANEL_SIZE), (23, 29, 40))
            scene = Image.fromarray(raw_array).resize(
                (SCENE_SIZE, SCENE_SIZE), Image.Resampling.LANCZOS
            )
            canvas.paste(scene, (scene_left, SCENE_TOP))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle(
                (
                    scene_left - 4,
                    SCENE_TOP - 4,
                    scene_left + SCENE_SIZE + 3,
                    SCENE_TOP + SCENE_SIZE + 3,
                ),
                outline=(100, 116, 139),
                width=4,
            )
            draw.text(
                (16, 26),
                LABELS[variant],
                fill=(248, 250, 252),
                font=title_font,
                anchor="lm",
            )
            draw.text(
                (752, 26),
                f"t = {frame_index / FPS:.3f} s",
                fill=(203, 213, 225),
                font=status_font,
                anchor="rm",
            )
            draw.text((16, 102), "INTERVENTION", fill=(248, 113, 113), font=eyebrow_font)
            draw.text((16, 126), detail, fill=(248, 250, 252), font=detail_font)
            draw.text((16, 150), subdetail, fill=(203, 213, 225), font=small_font)
            draw.text((16, 176), "Event time", fill=(148, 163, 184), font=small_font)
            draw.text(
                (16, 194),
                f"{event_frame / FPS:.3f} s",
                fill=(203, 213, 225),
                font=small_font,
            )
            draw.text((608, 102), "MODEL", fill=(96, 165, 250), font=eyebrow_font)
            draw.text((608, 126), "Step 10,000", fill=(248, 250, 252), font=detail_font)
            draw.text((608, 152), "teacher-forced", fill=(203, 213, 225), font=small_font)
            draw.text((608, 172), "8×8 FSQ tokens", fill=(203, 213, 225), font=small_font)
            draw.text((608, 204), "Current PPL", fill=(148, 163, 184), font=small_font)
            draw.text(
                (608, 224),
                format_ppl(frame_ppl[variant_index, frame_index]),
                fill=(251, 146, 60),
                font=detail_font,
            )
            plot = Image.open(
                plot_dirs[variant] / f"frame_{frame_index:03d}.png"
            ).convert("RGB")
            canvas.paste(plot, (0, PLOT_TOP))
            ImageDraw.Draw(canvas).rectangle(
                (0, PLOT_TOP - 4, PANEL_SIZE - 1, PLOT_TOP - 1),
                fill=(100, 116, 139),
            )
            canvas.save(
                panel_dir / f"frame_{frame_index:03d}.png", compress_level=1
            )
        print(f"Rendered scene panels for {variant}", flush=True)
    return panel_dirs


def render_grid(panel_dirs: dict[str, Path], output_dir: Path) -> Path:
    grid_dir = output_dir / "grid_frames"
    grid_dir.mkdir(parents=True, exist_ok=True)
    width = PANEL_SIZE * len(DISPLAY_VARIANTS)
    border = (100, 116, 139)
    for frame_index in range(FRAMES):
        canvas = Image.new("RGB", (width, PANEL_SIZE), (23, 29, 40))
        for column, variant in enumerate(DISPLAY_VARIANTS):
            panel = Image.open(
                panel_dirs[variant] / f"frame_{frame_index:03d}.png"
            ).convert("RGB")
            canvas.paste(panel, (column * PANEL_SIZE, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, width - 1, 3), fill=border)
        draw.rectangle((0, PANEL_SIZE - 4, width - 1, PANEL_SIZE - 1), fill=border)
        for x0 in (0, PANEL_SIZE - 2, 2 * PANEL_SIZE - 2, width - 4):
            draw.rectangle((x0, 0, x0 + 3, PANEL_SIZE - 1), fill=border)
        canvas.save(grid_dir / f"frame_{frame_index:03d}.png", compress_level=1)
    return grid_dir


def encode_video(grid_dir: Path, output_dir: Path) -> Path:
    output = output_dir / "step10000_three_impossible_events_surprisal.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(FPS),
            "-i",
            str(grid_dir / "frame_%03d.png"),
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


def main() -> None:
    args = parse_args()
    event_frame = event_frame_from_seconds(args.event_seconds)
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    renderer = SubpixelCircleRenderer(radius=RADIUS)
    spec = make_spec(args.speed)
    frames_by_variant: dict[str, torch.Tensor] = {}
    positions_by_variant: dict[str, np.ndarray] = {}
    colors_by_variant: dict[str, list[list[str]]] = {}
    print("Simulating matched impossible-event variants", flush=True)
    for variant in VARIANTS:
        frames, positions, colors = simulate_variant(
            spec, variant, event_frame, renderer
        )
        frames_by_variant[variant] = frames
        positions_by_variant[variant] = positions
        colors_by_variant[variant] = colors
    control = frames_by_variant["control"]
    for variant in DISPLAY_VARIANTS:
        if not torch.equal(control[:event_frame], frames_by_variant[variant][:event_frame]):
            raise RuntimeError(f"{variant} differs from control before the event")

    arrays_by_variant = save_raw_frames(frames_by_variant, output_dir)
    codes, token_nll, frame_mean_nll, encoding_seconds, scoring_seconds = encode_and_score(
        frames_by_variant,
        model_path,
        fsq_checkpoint,
        args.encode_batch_size,
    )
    for variant_index in range(1, len(VARIANTS)):
        if not np.array_equal(codes[0, :event_frame], codes[variant_index, :event_frame]):
            raise RuntimeError("pre-event FSQ codes do not match control")
        if not np.array_equal(
            frame_mean_nll[0, :event_frame], frame_mean_nll[variant_index, :event_frame]
        ):
            raise RuntimeError("pre-event NLL does not match control")
    frame_ppl = np.exp(frame_mean_nll)
    np.savez_compressed(
        output_dir / "scores.npz",
        codes=codes,
        token_nll=token_nll,
        frame_mean_nll=frame_mean_nll,
        frame_ppl=frame_ppl,
    )

    with (output_dir / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["frame", "time_seconds"]
        for variant in VARIANTS:
            fields.extend((f"{variant}_mean_nll", f"{variant}_ppl"))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for frame_index in range(FRAMES):
            row: dict[str, object] = {
                "frame": frame_index,
                "time_seconds": frame_index / FPS,
            }
            for variant_index, variant in enumerate(VARIANTS):
                row[f"{variant}_mean_nll"] = frame_mean_nll[variant_index, frame_index]
                row[f"{variant}_ppl"] = frame_ppl[variant_index, frame_index]
            writer.writerow(row)

    print("Rendering animated PPL plots", flush=True)
    plot_dirs = render_plot_frames(frame_ppl, event_frame, output_dir)
    panel_dirs = render_panels(
        arrays_by_variant,
        frame_ppl,
        event_frame,
        plot_dirs,
        output_dir,
    )
    grid_dir = render_grid(panel_dirs, output_dir)
    video = encode_video(grid_dir, output_dir)
    Image.open(grid_dir / f"frame_{event_frame:03d}.png").save(
        output_dir / "preview_event.png", compress_level=1
    )
    Image.open(grid_dir / "frame_063.png").save(
        output_dir / "preview_end.png", compress_level=1
    )

    event_summaries = {}
    control_ppl = float(frame_ppl[0, event_frame])
    for variant_index, variant in enumerate(DISPLAY_VARIANTS, start=1):
        anomaly_ppl = float(frame_ppl[variant_index, event_frame])
        ratio = anomaly_ppl / control_ppl
        event_summaries[variant] = {
            "label": LABELS[variant],
            "event_frame_control_ppl": control_ppl,
            "event_frame_anomaly_ppl": anomaly_ppl,
            "event_frame_ppl_ratio": ratio,
            "additional_nats_per_visual_token": math.log(ratio),
        }
    metadata = {
        "artifact": "one_by_three_impossible_event_surprisal_video",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "transformer_step": 10014,
        "displayed_step": 10000,
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "design": {
            "layout": [1, 3],
            "resolution": [PANEL_SIZE * 3, PANEL_SIZE],
            "frames": FRAMES,
            "fps": FPS,
            "duration_seconds": FRAMES / FPS,
            "event_frame": event_frame,
            "event_time_seconds": event_frame / FPS,
            "variants": list(DISPLAY_VARIANTS),
            "matching": f"Raw frames, FSQ codes, and NLL are identical through frame {event_frame - 1}.",
            "control": {
                "initial_position_xy": list(spec.position),
                "initial_velocity_xy_px_s": list(spec.velocity),
                "color": "blue",
                "radius_pixels": RADIUS,
                "training_speed_range_px_s": [38.0, 72.0],
            },
        },
        "scoring": {
            "mode": "teacher forced",
            "frame_definition": "exp(mean NLL of the 64 visual FSQ-token targets for that frame)",
            "excluded_from_frame_average": ["FRAME_START", "BOS", "EOS"],
            "plot_y_scale": "shared log scale across all three panels",
        },
        "event_summaries": event_summaries,
        "timing": {
            "encoding_seconds": encoding_seconds,
            "scoring_seconds": scoring_seconds,
        },
        "artifacts": {
            "video": str(video),
            "video_sha256": sha256(video),
            "scores": str(output_dir / "scores.npz"),
            "per_frame_csv": str(output_dir / "per_frame.csv"),
            "grid_frames": str(grid_dir),
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "event": "done",
                "event_summaries": event_summaries,
                **metadata["artifacts"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
