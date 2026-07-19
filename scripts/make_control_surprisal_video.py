#!/usr/bin/env python3
"""Render an in-distribution control video with frame-wise model perplexity."""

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
import pymunk
import torch
from mlx_lm import load
from PIL import Image, ImageDraw, ImageFont

from evaluate_collision_ppl import (
    FPS,
    FRAMES,
    FSQ_CODEBOOK_SIZE,
    PHYSICS_HZ,
    RADIUS,
    encode_frames,
    load_autoencoder,
    make_document,
    score_pair,
)
from tinyworld.online_circles import COLOR_NAMES, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


TRAINING_SPEED_RANGE = (38.0, 72.0)
CANVAS_SIZE = 768
SCENE_SIZE = 416
SCENE_TOP = 52
PLOT_TOP = 468
PLOT_HEIGHT = CANVAS_SIZE - PLOT_TOP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=56.0)
    parser.add_argument("--start-x", type=float, default=32.0)
    parser.add_argument("--y", type=float, default=128.0)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument(
        "--disappear-at-seconds",
        type=float,
        help="Replace the ball with an empty white scene from this exact frame time onward.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_control(
    speed: float, start_x: float, y: float
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Use the training simulation parameters with a controlled initial state."""
    if not TRAINING_SPEED_RANGE[0] <= speed <= TRAINING_SPEED_RANGE[1]:
        raise ValueError(
            f"speed must be in the training range {TRAINING_SPEED_RANGE}, got {speed}"
        )
    margin = RADIUS + 3.0
    if not margin <= start_x <= IMAGE_SIZE - margin or not margin <= y <= IMAGE_SIZE - margin:
        raise ValueError("the initial ball center is too close to a wall")

    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    space.damping = 1.0
    space.iterations = 20
    space.sleep_time_threshold = math.inf

    wall_margin = 2.0
    walls = [
        pymunk.Segment(space.static_body, (wall_margin, wall_margin), (IMAGE_SIZE - wall_margin, wall_margin), 1.0),
        pymunk.Segment(space.static_body, (wall_margin, IMAGE_SIZE - wall_margin), (IMAGE_SIZE - wall_margin, IMAGE_SIZE - wall_margin), 1.0),
        pymunk.Segment(space.static_body, (wall_margin, wall_margin), (wall_margin, IMAGE_SIZE - wall_margin), 1.0),
        pymunk.Segment(space.static_body, (IMAGE_SIZE - wall_margin, wall_margin), (IMAGE_SIZE - wall_margin, IMAGE_SIZE - wall_margin), 1.0),
    ]
    for wall in walls:
        wall.elasticity = 0.98
        wall.friction = 0.05
    space.add(*walls)

    mass = math.pi * RADIUS**2 / 1_000.0
    body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0.0, RADIUS))
    body.position = (start_x, y)
    body.velocity = (speed, 0.0)
    body.angular_velocity = 1.0
    shape = pymunk.Circle(body, RADIUS)
    shape.elasticity = 0.94
    shape.friction = 0.08
    space.add(body, shape)

    renderer = SubpixelCircleRenderer(radius=RADIUS)
    blue_index = COLOR_NAMES.index("blue")
    substeps_per_frame = PHYSICS_HZ // FPS
    frames: list[torch.Tensor] = []
    positions: list[tuple[float, float]] = []
    velocities: list[tuple[float, float]] = []
    for frame_index in range(FRAMES):
        if frame_index:
            for _ in range(substeps_per_frame):
                space.step(1.0 / PHYSICS_HZ)
        position = (float(body.position.x), float(body.position.y))
        velocity = (float(body.velocity.x), float(body.velocity.y))
        positions.append(position)
        velocities.append(velocity)
        frames.append(renderer.render([position], [blue_index], y_up=True))
    return torch.stack(frames), np.asarray(positions), np.asarray(velocities)


def apply_disappearance(
    frames: torch.Tensor, disappear_at_seconds: float | None
) -> tuple[torch.Tensor, int | None]:
    if disappear_at_seconds is None:
        return frames, None
    frame_float = disappear_at_seconds * FPS
    event_frame = round(frame_float)
    if not math.isclose(frame_float, event_frame, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("disappearance time must fall exactly on an 8 FPS frame boundary")
    if not 1 <= event_frame < FRAMES:
        raise ValueError(f"disappearance frame must be in [1, {FRAMES - 1}]")
    intervened = frames.clone()
    intervened[event_frame:] = 255
    return intervened, event_frame


def score_control(
    model_path: Path,
    fsq_checkpoint: Path,
    frames: torch.Tensor,
    encode_batch_size: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ encoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    started = time.perf_counter()
    frame_codes = encode_frames(autoencoder, frames, device, encode_batch_size)
    encoding_seconds = time.perf_counter() - started
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")
    document = make_document(frame_codes)
    started = time.perf_counter()
    token_nll, targets = score_pair(model, document[None, :])
    scoring_seconds = time.perf_counter() - started
    token_nll = token_nll[0]
    targets = targets[0]
    del model
    mx.clear_cache()

    frame_mean_nll = np.empty(FRAMES, dtype=np.float64)
    for frame_index in range(FRAMES):
        # NLL index 1 is the first visual token: index 0 predicts FRAME_START.
        start = 1 + frame_index * 65
        frame_mean_nll[frame_index] = token_nll[start : start + 64].mean()
    frame_ppl = np.exp(frame_mean_nll)
    return (
        frame_codes,
        token_nll,
        targets,
        frame_mean_nll,
        frame_ppl,
        encoding_seconds,
        scoring_seconds,
    )


def write_raw_frames(frames: torch.Tensor, output_dir: Path) -> tuple[Path, np.ndarray]:
    raw_dir = output_dir / "raw_frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    arrays = frames.permute(0, 2, 3, 1).numpy()
    for frame_index, array in enumerate(arrays):
        Image.fromarray(array).save(raw_dir / f"frame_{frame_index:03d}.png", compress_level=1)
    return raw_dir, arrays


def render_plot_frames(
    frame_ppl: np.ndarray, output_dir: Path, event_frame: int | None
) -> Path:
    plot_dir = output_dir / "plot_frames"
    plot_dir.mkdir(parents=True, exist_ok=True)
    times = np.arange(FRAMES, dtype=np.float64) / FPS
    lower = max(0.8, float(frame_ppl.min()) * 0.78)
    upper = float(frame_ppl.max()) * 1.35

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
        }
    )
    figure = plt.figure(figsize=(CANVAS_SIZE / 100, PLOT_HEIGHT / 100), dpi=100, facecolor="#f8fafc")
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
    if event_frame is not None:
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
            f"ball disappears\n{event_time:.3f} s",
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
        line.set_data(times[visible], frame_ppl[visible])
        marker.set_data([times[frame_index]], [frame_ppl[frame_index]])
        cursor.set_xdata([times[frame_index], times[frame_index]])
        value_text.set_text(
            f"frame {frame_index + 1}/64  ·  PPL {frame_ppl[frame_index]:.3f}"
        )
        figure.savefig(
            plot_dir / f"frame_{frame_index:03d}.png",
            dpi=100,
            facecolor=figure.get_facecolor(),
        )
        if (frame_index + 1) % 8 == 0:
            print(f"Rendered {frame_index + 1}/64 plot frames", flush=True)
    plt.close(figure)
    return plot_dir


def make_video_frames(
    raw_arrays: np.ndarray,
    frame_ppl: np.ndarray,
    plot_dir: Path,
    output_dir: Path,
    speed: float,
    event_frame: int | None,
) -> Path:
    composite_dir = output_dir / "composite_frames"
    composite_dir.mkdir(parents=True, exist_ok=True)
    title_font = load_font(20, bold=True)
    status_font = load_font(14)
    eyebrow_font = load_font(12, bold=True)
    detail_font = load_font(15)
    small_font = load_font(12)
    scene_left = (CANVAS_SIZE - SCENE_SIZE) // 2

    for frame_index, raw_array in enumerate(raw_arrays):
        canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), (23, 29, 40))
        draw = ImageDraw.Draw(canvas)
        scene = Image.fromarray(raw_array).resize(
            (SCENE_SIZE, SCENE_SIZE), Image.Resampling.LANCZOS
        )
        canvas.paste(scene, (scene_left, SCENE_TOP))
        draw.rectangle(
            (scene_left - 4, SCENE_TOP - 4, scene_left + SCENE_SIZE + 3, SCENE_TOP + SCENE_SIZE + 3),
            outline=(100, 116, 139),
            width=4,
        )
        title = (
            "Control: in-distribution blue ball"
            if event_frame is None
            else f"Intervention: blue ball disappears at {event_frame / FPS:.1f} s"
        )
        draw.text(
            (16, 26),
            title,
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

        if event_frame is None:
            draw.text((16, 102), "CONTROL", fill=(96, 165, 250), font=eyebrow_font)
            draw.text((16, 126), "1 blue ball", fill=(248, 250, 252), font=detail_font)
            draw.text((16, 150), f"{speed:g} px/s", fill=(248, 250, 252), font=detail_font)
            draw.text((16, 176), "Training range", fill=(148, 163, 184), font=small_font)
            draw.text((16, 194), "38–72 px/s", fill=(203, 213, 225), font=small_font)
        else:
            event_time = event_frame / FPS
            draw.text((16, 102), "INTERVENTION", fill=(248, 113, 113), font=eyebrow_font)
            draw.text((16, 126), "ball disappears", fill=(248, 250, 252), font=detail_font)
            draw.text((16, 150), f"t = {event_time:.3f} s", fill=(248, 250, 252), font=detail_font)
            draw.text((16, 176), "Matched control", fill=(148, 163, 184), font=small_font)
            draw.text((16, 194), "before event", fill=(203, 213, 225), font=small_font)

        draw.text((608, 102), "MODEL", fill=(96, 165, 250), font=eyebrow_font)
        draw.text((608, 126), "Step 10,000", fill=(248, 250, 252), font=detail_font)
        draw.text((608, 152), "teacher-forced", fill=(203, 213, 225), font=small_font)
        draw.text((608, 172), "8×8 FSQ tokens", fill=(203, 213, 225), font=small_font)
        draw.text((608, 204), "Current PPL", fill=(148, 163, 184), font=small_font)
        draw.text(
            (608, 224),
            f"{frame_ppl[frame_index]:.3f}",
            fill=(251, 146, 60),
            font=detail_font,
        )

        plot = Image.open(plot_dir / f"frame_{frame_index:03d}.png").convert("RGB")
        if plot.size != (CANVAS_SIZE, PLOT_HEIGHT):
            plot = plot.resize((CANVAS_SIZE, PLOT_HEIGHT), Image.Resampling.LANCZOS)
        canvas.paste(plot, (0, PLOT_TOP))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, PLOT_TOP - 4, CANVAS_SIZE - 1, PLOT_TOP - 1), fill=(100, 116, 139))
        canvas.save(composite_dir / f"frame_{frame_index:03d}.png", compress_level=1)
    return composite_dir


def encode_video(
    composite_dir: Path, output_dir: Path, event_frame: int | None
) -> Path:
    stem = (
        "control_blue_ball_surprisal_step10000"
        if event_frame is None
        else f"blue_ball_disappears_t{event_frame / FPS:g}_surprisal_step10000"
    )
    video = output_dir / f"{stem}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(FPS),
            "-i",
            str(composite_dir / "frame_%03d.png"),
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
            str(video),
        ],
        check=True,
    )
    return video


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Simulating the in-distribution control", flush=True)
    control_frames, positions, velocities = make_control(args.speed, args.start_x, args.y)
    frames, event_frame = apply_disappearance(
        control_frames, args.disappear_at_seconds
    )
    raw_dir, raw_arrays = write_raw_frames(frames, output_dir)
    (
        frame_codes,
        token_nll,
        targets,
        frame_mean_nll,
        frame_ppl,
        encoding_seconds,
        scoring_seconds,
    ) = score_control(
        model_path,
        fsq_checkpoint,
        frames,
        args.encode_batch_size,
    )
    np.savez_compressed(
        output_dir / "scores.npz",
        frame_codes=frame_codes,
        token_nll=token_nll,
        targets=targets,
        frame_mean_nll=frame_mean_nll,
        frame_ppl=frame_ppl,
        positions_xy=positions,
        velocities_xy=velocities,
    )

    with (output_dir / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("frame", "time_seconds", "mean_visual_token_nll", "frame_ppl", "x", "y", "vx", "vy"),
        )
        writer.writeheader()
        for frame_index in range(FRAMES):
            writer.writerow(
                {
                    "frame": frame_index,
                    "time_seconds": frame_index / FPS,
                    "mean_visual_token_nll": frame_mean_nll[frame_index],
                    "frame_ppl": frame_ppl[frame_index],
                    "x": positions[frame_index, 0],
                    "y": positions[frame_index, 1],
                    "vx": velocities[frame_index, 0],
                    "vy": velocities[frame_index, 1],
                }
            )

    print("Rendering the animated surprisal plot", flush=True)
    plot_dir = render_plot_frames(frame_ppl, output_dir, event_frame)
    composite_dir = make_video_frames(
        raw_arrays, frame_ppl, plot_dir, output_dir, args.speed, event_frame
    )
    video = encode_video(composite_dir, output_dir, event_frame)
    Image.open(composite_dir / "frame_000.png").save(output_dir / "preview_start.png")
    Image.open(composite_dir / "frame_032.png").save(output_dir / "preview_middle.png")

    aggregate_mean_nll = float(frame_mean_nll.mean())
    result = {
        "artifact": (
            "in_distribution_blue_ball_frame_surprisal_video"
            if event_frame is None
            else "blue_ball_disappearance_frame_surprisal_video"
        ),
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "transformer_step": 10014,
        "displayed_step": 10000,
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "control": {
            "frames": FRAMES,
            "fps": FPS,
            "duration_seconds": FRAMES / FPS,
            "ball_count": 1,
            "color": "blue",
            "radius_pixels": RADIUS,
            "initial_position_xy": [args.start_x, args.y],
            "initial_velocity_xy_px_s": [args.speed, 0.0],
            "training_speed_range_px_s": list(TRAINING_SPEED_RANGE),
            "physics_hz": PHYSICS_HZ,
            "simulation": "same Pymunk wall, ball, friction, elasticity, and rendering parameters as training",
            "intervention": (
                None
                if event_frame is None
                else {
                    "kind": "ball_disappearance",
                    "first_absent_frame": event_frame,
                    "first_absent_time_seconds": event_frame / FPS,
                    "frames_before_event_identical_to_control": event_frame,
                }
            ),
        },
        "scoring": {
            "mode": "teacher forced",
            "frame_definition": "exp(mean NLL of the 64 visual FSQ-token targets for that frame)",
            "excluded_from_frame_average": ["FRAME_START", "BOS", "EOS"],
            "within_frame_order": "8x8 FSQ tokens in raster order",
            "displayed_video": "raw ground-truth simulator frames; FSQ is used only for transformer scoring",
            "aggregate_visual_token_mean_nll": aggregate_mean_nll,
            "aggregate_visual_token_ppl": float(math.exp(aggregate_mean_nll)),
            "frame_ppl_min": float(frame_ppl.min()),
            "frame_ppl_max": float(frame_ppl.max()),
            "frame_ppl": frame_ppl.tolist(),
            "plot_y_scale": "log",
        },
        "timing": {
            "encoding_seconds": encoding_seconds,
            "scoring_seconds": scoring_seconds,
        },
        "artifacts": {
            "video": str(video),
            "video_sha256": sha256(video),
            "raw_frames": str(raw_dir),
            "plot_frames": str(plot_dir),
            "composite_frames": str(composite_dir),
            "scores": str(output_dir / "scores.npz"),
            "per_frame_csv": str(output_dir / "per_frame.csv"),
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "done", **result["scoring"], **result["artifacts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
