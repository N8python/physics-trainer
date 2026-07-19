#!/usr/bin/env python3
"""Generate a deterministic toy dataset of colored shapes on white backgrounds."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


IMAGE_SIZE = 256
DEFAULT_TOTAL = 100_000
DEFAULT_SEED = 20_260_717
DEFAULT_DISTRIBUTION = {
    0: 1_000,
    1: 30_000,
    2: 20_000,
    3: 20_000,
    4: 10_000,
    5: 10_000,
    6: 9_000,
}
COLORS = {
    "red": (255, 0, 0),
    "blue": (0, 0, 255),
    "green": (0, 255, 0),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
}
SHAPE_TYPES = ("circle", "triangle", "square")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/toy_shapes_100k"),
        help="Dataset root directory",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 1))
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument(
        "--supersample",
        type=int,
        default=2,
        help="Draw at this multiple of 256 and downsample for anti-aliased edges",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory (default is resumable generation)",
    )
    return parser.parse_args()


def build_count_schedule(seed: int) -> list[int]:
    counts = [count for count, amount in DEFAULT_DISTRIBUTION.items() for _ in range(amount)]
    if len(counts) != DEFAULT_TOTAL:
        raise ValueError(f"distribution has {len(counts)} entries, expected {DEFAULT_TOTAL}")
    random.Random(seed).shuffle(counts)
    return counts


def radius_bounds(num_shapes: int) -> tuple[float, float]:
    # Keep crowded scenes legible while allowing large single-object examples.
    maximum = {1: 60.0, 2: 48.0, 3: 40.0, 4: 34.0, 5: 30.0, 6: 27.0}[num_shapes]
    return 15.0, maximum


def place_shapes(rng: random.Random, num_shapes: int) -> list[tuple[float, float, float]]:
    if num_shapes == 0:
        return []

    min_radius, max_radius = radius_bounds(num_shapes)
    edge_padding = 4.0
    object_gap = 3.0

    # Re-sample a scene if sequential rejection happens to paint itself into a corner.
    for _scene_attempt in range(100):
        radii = [rng.uniform(min_radius, max_radius) for _ in range(num_shapes)]
        placements: list[tuple[float, float, float] | None] = [None] * num_shapes
        for shape_index in sorted(range(num_shapes), key=radii.__getitem__, reverse=True):
            radius = radii[shape_index]
            low = radius + edge_padding
            high = IMAGE_SIZE - radius - edge_padding
            for _position_attempt in range(1_000):
                x = rng.uniform(low, high)
                y = rng.uniform(low, high)
                if all(
                    math.hypot(x - other_x, y - other_y)
                    >= radius + other_radius + object_gap
                    for placed in placements
                    if placed is not None
                    for other_x, other_y, other_radius in (placed,)
                ):
                    placements[shape_index] = (x, y, radius)
                    break
            else:
                break
        if all(placement is not None for placement in placements):
            return [placement for placement in placements if placement is not None]

    raise RuntimeError(f"could not place {num_shapes} non-overlapping shapes")


def polygon_vertices(
    shape_type: str,
    center_x: float,
    center_y: float,
    radius: float,
    rotation_degrees: float,
    scale: int,
) -> list[tuple[float, float]]:
    sides = 3 if shape_type == "triangle" else 4
    rotation = math.radians(rotation_degrees)
    return [
        (
            scale * (center_x + radius * math.cos(rotation + 2.0 * math.pi * i / sides)),
            scale * (center_y + radius * math.sin(rotation + 2.0 * math.pi * i / sides)),
        )
        for i in range(sides)
    ]


def scene_spec(index: int, num_shapes: int, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # A per-index seed makes every image independent of process count and scheduling.
    image_seed = (seed + index * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    rng = random.Random(image_seed)
    placements = place_shapes(rng, num_shapes)
    selected_colors = rng.sample(list(COLORS), num_shapes)

    shapes: list[dict[str, Any]] = []
    for (center_x, center_y, radius), color_name in zip(placements, selected_colors):
        shape_type = rng.choice(SHAPE_TYPES)
        shapes.append(
            {
                "type": shape_type,
                "color": color_name,
                "rgb": list(COLORS[color_name]),
                "center": [round(center_x, 4), round(center_y, 4)],
                "radius": round(radius, 4),
                "rotation_degrees": round(rng.uniform(0.0, 360.0), 4),
            }
        )

    record = {
        "index": index,
        "file": f"images/{index:06d}.png",
        "num_shapes": num_shapes,
        "shapes": shapes,
    }
    return record, shapes


def render_scene(shapes: list[dict[str, Any]], supersample: int) -> Image.Image:
    canvas_size = IMAGE_SIZE * supersample
    image = Image.new("RGB", (canvas_size, canvas_size), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    for shape in shapes:
        center_x, center_y = shape["center"]
        radius = shape["radius"]
        fill = tuple(shape["rgb"])
        if shape["type"] == "circle":
            draw.ellipse(
                (
                    supersample * (center_x - radius),
                    supersample * (center_y - radius),
                    supersample * (center_x + radius),
                    supersample * (center_y + radius),
                ),
                fill=fill,
            )
        else:
            draw.polygon(
                polygon_vertices(
                    shape["type"],
                    center_x,
                    center_y,
                    radius,
                    shape["rotation_degrees"],
                    supersample,
                ),
                fill=fill,
            )

    if supersample > 1:
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    return image


def write_batch(task: tuple[int, list[tuple[int, int]], str, int, int]) -> tuple[int, int, int]:
    batch_index, entries, output_string, seed, supersample = task
    output = Path(output_string)
    images_dir = output / "images"
    metadata_dir = output / "metadata_shards"
    generated = 0
    records: list[dict[str, Any]] = []

    for index, num_shapes in entries:
        record, shapes = scene_spec(index, num_shapes, seed)
        image_path = images_dir / f"{index:06d}.png"
        if not image_path.exists() or image_path.stat().st_size == 0:
            image = render_scene(shapes, supersample)
            temporary_path = image_path.with_suffix(".png.tmp")
            image.save(temporary_path, format="PNG", compress_level=1)
            os.replace(temporary_path, image_path)
            generated += 1
        records.append(record)

    shard_path = metadata_dir / f"{batch_index:05d}.jsonl"
    temporary_shard = shard_path.with_suffix(".jsonl.tmp")
    with temporary_shard.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    os.replace(temporary_shard, shard_path)
    return batch_index, len(entries), generated


def combine_metadata(output: Path, num_batches: int) -> None:
    manifest_path = output / "manifest.jsonl"
    temporary_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with temporary_manifest.open("wb") as destination:
        for batch_index in range(num_batches):
            shard_path = output / "metadata_shards" / f"{batch_index:05d}.jsonl"
            with shard_path.open("rb") as source:
                shutil.copyfileobj(source, destination)
    os.replace(temporary_manifest, manifest_path)


def write_preview(output: Path, count_schedule: list[int]) -> None:
    examples_per_count = 3
    header_height = 24
    preview = Image.new(
        "RGB",
        (7 * IMAGE_SIZE, header_height + examples_per_count * IMAGE_SIZE),
        (210, 210, 210),
    )
    draw = ImageDraw.Draw(preview)
    selected: dict[int, list[int]] = {count: [] for count in range(7)}
    for index, count in enumerate(count_schedule):
        if len(selected[count]) < examples_per_count:
            selected[count].append(index)
        if all(len(indices) == examples_per_count for indices in selected.values()):
            break

    for count in range(7):
        draw.text((count * IMAGE_SIZE + 8, 6), f"{count} shapes", fill=(0, 0, 0))
        for row, index in enumerate(selected[count]):
            with Image.open(output / "images" / f"{index:06d}.png") as image:
                preview.paste(image.convert("RGB"), (count * IMAGE_SIZE, header_height + row * IMAGE_SIZE))
    preview.save(output / "preview.png", format="PNG", compress_level=1)


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.supersample < 1:
        raise ValueError("workers, batch-size, and supersample must all be positive")

    output = args.output.expanduser().resolve()
    if args.overwrite and output.exists():
        shutil.rmtree(output)
    images_dir = output / "images"
    metadata_dir = output / "metadata_shards"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    count_schedule = build_count_schedule(args.seed)
    indexed_counts = list(enumerate(count_schedule))
    batches = [
        indexed_counts[start : start + args.batch_size]
        for start in range(0, len(indexed_counts), args.batch_size)
    ]
    tasks = [
        (batch_index, entries, str(output), args.seed, args.supersample)
        for batch_index, entries in enumerate(batches)
    ]

    started = time.monotonic()
    completed = 0
    generated = 0
    print(
        f"Generating {len(count_schedule):,} images in {len(batches)} batches "
        f"with {args.workers} workers -> {output}",
        flush=True,
    )
    with mp.Pool(processes=args.workers) as pool:
        for _batch_index, batch_count, batch_generated in pool.imap_unordered(write_batch, tasks):
            completed += batch_count
            generated += batch_generated
            if completed % 5_000 == 0 or completed == len(count_schedule):
                elapsed = time.monotonic() - started
                rate = completed / elapsed if elapsed else 0.0
                print(
                    f"progress={completed:,}/{len(count_schedule):,} "
                    f"new={generated:,} rate={rate:,.1f} images/s elapsed={elapsed:.1f}s",
                    flush=True,
                )

    combine_metadata(output, len(batches))
    write_preview(output, count_schedule)
    config = {
        "description": "Colored circles, equilateral triangles, and squares on white backgrounds",
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "image_mode": "RGB",
        "image_format": "PNG",
        "total_images": len(count_schedule),
        "seed": args.seed,
        "supersample": args.supersample,
        "non_overlapping": True,
        "fully_in_frame": True,
        "shape_types": list(SHAPE_TYPES),
        "colors": {name: list(rgb) for name, rgb in COLORS.items()},
        "count_distribution": {str(k): v for k, v in DEFAULT_DISTRIBUTION.items()},
        "actual_count_distribution": dict(sorted(Counter(count_schedule).items())),
    }
    with (output / "dataset.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")

    elapsed = time.monotonic() - started
    print(
        f"Done: {len(count_schedule):,} images ({generated:,} newly rendered) in {elapsed:.1f}s. "
        f"Manifest: {output / 'manifest.jsonl'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
