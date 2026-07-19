#!/usr/bin/env python3
"""Simulate rigid toy shapes and reconstruct each sampled frame with FSQ."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pymunk
import torch
from PIL import Image, ImageDraw, ImageFont

from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig


IMAGE_SIZE = 256
COLORS = {
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "green": (0, 255, 0),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/fsq_8x8x6_5p98m/checkpoints/best.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/fsq_8x8x6_5p98m/video_eval/physics_seed_20260718"),
    )
    parser.add_argument("--seed", type=int, default=20_260_718)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--physics-hz", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--supersample", type=int, default=2)
    parser.add_argument(
        "--scene",
        choices=("mixed", "large-circles-squares", "six-fixed-circles"),
        default="mixed",
        help="Shape composition and size range for the simulated scene.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def polygon_vertices(shape_type: str, radius: float) -> list[tuple[float, float]]:
    sides = 3 if shape_type == "triangle" else 4
    return [
        (
            radius * math.cos(2.0 * math.pi * index / sides),
            radius * math.sin(2.0 * math.pi * index / sides),
        )
        for index in range(sides)
    ]


def place_centers(
    rng: random.Random,
    radii: list[float],
) -> list[tuple[float, float]]:
    placements: list[tuple[float, float] | None] = [None] * len(radii)
    for index in sorted(range(len(radii)), key=radii.__getitem__, reverse=True):
        radius = radii[index]
        low = radius + 5.0
        high = IMAGE_SIZE - radius - 5.0
        for _ in range(5_000):
            center = (rng.uniform(low, high), rng.uniform(low, high))
            if all(
                math.hypot(center[0] - placed[0], center[1] - placed[1])
                >= radius + radii[other_index] + 5.0
                for other_index, placed in enumerate(placements)
                if placed is not None
            ):
                placements[index] = center
                break
        else:
            raise RuntimeError("could not place six non-overlapping bodies")
    return [center for center in placements if center is not None]


def create_simulation(
    seed: int,
    scene: str,
) -> tuple[pymunk.Space, list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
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

    if scene == "mixed":
        shape_types = ["circle", "circle", "triangle", "triangle", "square", "square"]
        radius_range = (18.0, 26.0)
    elif scene == "large-circles-squares":
        shape_types = ["circle", "circle", "circle", "square", "square", "square"]
        radius_range = (28.0, 36.0)
    elif scene == "six-fixed-circles":
        shape_types = ["circle"] * 6
        radius_range = (16.0, 16.0)
    else:
        raise ValueError(f"unknown scene: {scene}")
    rng.shuffle(shape_types)
    color_names = list(COLORS)
    rng.shuffle(color_names)
    radii = [rng.uniform(*radius_range) for _ in shape_types]
    centers = place_centers(rng, radii)

    visuals: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for index, (shape_type, color_name, radius, center) in enumerate(
        zip(shape_types, color_names, radii, centers)
    ):
        mass = math.pi * radius * radius / 1_000.0
        vertices = None if shape_type == "circle" else polygon_vertices(shape_type, radius)
        moment = (
            pymunk.moment_for_circle(mass, 0.0, radius)
            if vertices is None
            else pymunk.moment_for_poly(mass, vertices)
        )
        body = pymunk.Body(mass, moment)
        body.position = center
        body.angle = rng.uniform(0.0, 2.0 * math.pi)

        speed = rng.uniform(38.0, 72.0)
        direction = rng.uniform(0.0, 2.0 * math.pi)
        body.velocity = (speed * math.cos(direction), speed * math.sin(direction))
        angular_speed = rng.uniform(0.55, 1.8)
        body.angular_velocity = angular_speed if rng.random() < 0.5 else -angular_speed

        physics_shape = (
            pymunk.Circle(body, radius)
            if vertices is None
            else pymunk.Poly(body, vertices)
        )
        physics_shape.elasticity = 0.94
        physics_shape.friction = 0.08
        space.add(body, physics_shape)

        visual = {
            "body": body,
            "type": shape_type,
            "radius": radius,
            "vertices": vertices,
            "rgb": COLORS[color_name],
        }
        visuals.append(visual)
        records.append(
            {
                "body": index,
                "type": shape_type,
                "color": color_name,
                "rgb": list(COLORS[color_name]),
                "radius": radius,
                "initial_position": [float(center[0]), float(center[1])],
                "initial_angle_radians": float(body.angle),
                "initial_velocity_pixels_per_second": [
                    float(body.velocity.x),
                    float(body.velocity.y),
                ],
                "initial_angular_velocity_radians_per_second": float(body.angular_velocity),
            }
        )

    return space, visuals, records


def render_frame(visuals: list[dict[str, Any]], supersample: int) -> Image.Image:
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE * supersample, IMAGE_SIZE * supersample),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    for visual in visuals:
        body: pymunk.Body = visual["body"]
        color = visual["rgb"]
        if visual["type"] == "circle":
            x = float(body.position.x) * supersample
            y = (IMAGE_SIZE - float(body.position.y)) * supersample
            radius = visual["radius"] * supersample
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        else:
            points = []
            for vertex in visual["vertices"]:
                world = body.local_to_world(vertex)
                points.append(
                    (
                        float(world.x) * supersample,
                        (IMAGE_SIZE - float(world.y)) * supersample,
                    )
                )
            draw.polygon(points, fill=color)
    return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def load_model(checkpoint_path: Path) -> tuple[FSQAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = checkpoint["model_config"]
    config = FSQAutoencoderConfig(
        image_size=int(saved["image_size"]),
        latent_size=int(saved["latent_size"]),
        base_channels=int(saved["base_channels"]),
        channel_multipliers=tuple(saved["channel_multipliers"]),
        num_res_blocks=int(saved["num_res_blocks"]),
        levels=tuple(saved["levels"]),
    )
    model = FSQAutoencoder(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.cuda().to(memory_format=torch.channels_last).eval()
    return model, checkpoint


def make_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def paired_frame(target: Image.Image, reconstruction: Image.Image, frame: int, fps: int) -> Image.Image:
    label_height = 36
    canvas = Image.new("RGB", (2 * IMAGE_SIZE, label_height + IMAGE_SIZE), (235, 235, 235))
    canvas.paste(target, (0, label_height))
    canvas.paste(reconstruction, (IMAGE_SIZE, label_height))
    draw = ImageDraw.Draw(canvas)
    font = make_font(15)
    draw.text((12, 9), "Ground truth", fill=(0, 0, 0), font=font)
    draw.text((IMAGE_SIZE + 12, 9), "8x8x6 FSQ reconstruction", fill=(0, 0, 0), font=font)
    time_text = f"t={frame / fps:.3f}s"
    draw.text((190, 10), time_text, fill=(60, 60, 60), font=make_font(11))
    return canvas


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for reconstruction")
    if args.duration <= 0 or args.fps <= 0 or args.physics_hz <= 0:
        raise ValueError("duration, fps, and physics-hz must be positive")
    frame_count_float = args.duration * args.fps
    frame_count = round(frame_count_float)
    if not math.isclose(frame_count_float, frame_count):
        raise ValueError("duration multiplied by fps must be an integer")
    if args.physics_hz % args.fps:
        raise ValueError("physics-hz must be divisible by fps")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    target_dir = output_dir / "ground_truth"
    reconstruction_dir = output_dir / "reconstruction"
    paired_dir = output_dir / "side_by_side"
    for directory in (target_dir, reconstruction_dir, paired_dir):
        directory.mkdir()

    print(f"Creating rigid-body scene={args.scene} with seed={args.seed}", flush=True)
    space, visuals, body_records = create_simulation(args.seed, args.scene)
    substeps_per_frame = args.physics_hz // args.fps
    targets: list[Image.Image] = []
    for frame_index in range(frame_count):
        if frame_index:
            for _ in range(substeps_per_frame):
                space.step(1.0 / args.physics_hz)
        frame = render_frame(visuals, args.supersample)
        frame.save(target_dir / f"frame_{frame_index:03d}.png", compress_level=1)
        targets.append(frame)
        if (frame_index + 1) % args.fps == 0:
            print(f"Simulated {frame_index + 1}/{frame_count} frames", flush=True)

    print(f"Loading checkpoint {checkpoint_path}", flush=True)
    model, checkpoint = load_model(checkpoint_path)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    target_tensor = torch.from_numpy(
        np.stack([np.asarray(frame, dtype=np.uint8) for frame in targets])
    ).permute(0, 3, 1, 2).float().div_(255.0)

    reconstructions: list[torch.Tensor] = []
    all_indices: list[torch.Tensor] = []
    level_counts = torch.zeros((6, 5), dtype=torch.long)
    raw_shape: list[int] | None = None
    with torch.inference_mode():
        for start in range(0, frame_count, args.batch_size):
            stop = min(start + args.batch_size, frame_count)
            batch = target_tensor[start:stop].cuda(non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, indices, raw = model(batch)
                quantized, _ = model.quantizer(raw)
            reconstructions.append(torch.sigmoid(logits.float()).cpu())
            all_indices.append(indices.cpu())
            digits = (quantized.float().cpu() * 2.0 + 2.0).round().long().clamp_(0, 4)
            for dimension in range(6):
                level_counts[dimension] += torch.bincount(
                    digits[:, dimension].flatten(), minlength=5
                )
            raw_shape = list(raw.shape[1:])
            print(f"Reconstructed frames {start}-{stop - 1}", flush=True)

    reconstruction_tensor = torch.cat(reconstructions)
    indices_tensor = torch.cat(all_indices)
    absolute = (reconstruction_tensor - target_tensor).abs()
    squared = (reconstruction_tensor - target_tensor).square()
    frame_mae = absolute.flatten(1).mean(dim=1)
    frame_mse = squared.flatten(1).mean(dim=1)
    frame_psnr = -10.0 * torch.log10(frame_mse.clamp_min(1e-12))
    code_counts = torch.bincount(indices_tensor.flatten(), minlength=model.codebook_size)
    probabilities = code_counts.double() / code_counts.sum()
    nonzero = probabilities > 0
    perplexity = torch.exp(
        -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
    ).item()

    for frame_index, (target, reconstruction) in enumerate(zip(targets, reconstruction_tensor)):
        array = (
            reconstruction.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)
        reconstruction_image = Image.fromarray(array, mode="RGB")
        reconstruction_image.save(
            reconstruction_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )
        paired_frame(target, reconstruction_image, frame_index, args.fps).save(
            paired_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )

    metrics = {
        "seed": args.seed,
        "scene": args.scene,
        "duration_seconds": args.duration,
        "fps": args.fps,
        "frame_count": frame_count,
        "sample_times_seconds": [index / args.fps for index in range(frame_count)],
        "physics_hz": args.physics_hz,
        "substeps_per_frame": substeps_per_frame,
        "body_count": len(body_records),
        "bodies": body_records,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "parameter_count": parameter_count,
        "latent_shape_channels_first": raw_shape,
        "token_grid": list(indices_tensor.shape[1:]),
        "codebook_size": model.codebook_size,
        "video_codes_used": int((code_counts > 0).sum()),
        "video_codebook_usage": float((code_counts > 0).sum()) / model.codebook_size,
        "video_code_perplexity": perplexity,
        "fsq_level_counts": level_counts.tolist(),
        "mean_absolute_error": float(absolute.mean()),
        "mean_squared_error": float(squared.mean()),
        "psnr_db": float(-10.0 * math.log10(max(float(squared.mean()), 1e-12))),
        "frame_mae": frame_mae.tolist(),
        "frame_mse": frame_mse.tolist(),
        "frame_psnr_db": frame_psnr.tolist(),
        "minimum_frame_psnr_db": float(frame_psnr.min()),
        "maximum_frame_psnr_db": float(frame_psnr.max()),
    }
    (output_dir / "video_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "event": "done",
                "output_dir": str(output_dir),
                "frames": frame_count,
                "mae": metrics["mean_absolute_error"],
                "psnr_db": metrics["psnr_db"],
                "codes_used": metrics["video_codes_used"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
