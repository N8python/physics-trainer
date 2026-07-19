#!/usr/bin/env python3
"""Compare physics-transformer perplexity with ball collisions on versus off."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pymunk
import torch
from mlx_lm import load

from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig
from tinyworld.online_circles import COLORS, COLOR_NAMES, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FSQ_CODEBOOK_SIZE = 5**6
BOS_TOKEN_ID = FSQ_CODEBOOK_SIZE
EOS_TOKEN_ID = FSQ_CODEBOOK_SIZE + 1
FRAME_START_TOKEN_ID = FSQ_CODEBOOK_SIZE + 3
FRAMES = 64
TOKENS_PER_FRAME = 64
FRAME_STRIDE = TOKENS_PER_FRAME + 1
DOCUMENT_TOKENS = 1 + FRAMES * FRAME_STRIDE + 1
RADIUS = 16
FPS = 8
PHYSICS_HZ = 120
BALL_CATEGORY = 0b01
WALL_CATEGORY = 0b10


@dataclass(frozen=True)
class BallSpec:
    position: tuple[float, float]
    velocity: tuple[float, float]
    angular_velocity: float
    color_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20_260_719)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument(
        "--intervention",
        choices=("collision_disabled", "color_switch"),
        default="collision_disabled",
        help="Paired counterfactual applied to the standard simulation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def splitmix64(value: int) -> int:
    mask = (1 << 64) - 1
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def place_centers(rng: random.Random, count: int) -> list[tuple[float, float]]:
    padding = RADIUS + 4.0
    minimum_distance = 2.0 * RADIUS + 4.0
    for _scene_attempt in range(64):
        centers: list[tuple[float, float]] = []
        for _ in range(count):
            for _position_attempt in range(512):
                center = (
                    rng.uniform(padding, IMAGE_SIZE - padding),
                    rng.uniform(padding, IMAGE_SIZE - padding),
                )
                if all(
                    math.hypot(center[0] - other[0], center[1] - other[1])
                    >= minimum_distance
                    for other in centers
                ):
                    centers.append(center)
                    break
            else:
                break
        if len(centers) == count:
            return centers
    raise RuntimeError(f"could not place {count} non-overlapping circles")


def sample_scene(seed: int, pair_index: int) -> list[BallSpec]:
    rng = random.Random(splitmix64(seed ^ pair_index))
    count = rng.randint(1, 6)
    centers = place_centers(rng, count)
    color_indices = rng.sample(range(len(COLORS)), count)
    balls: list[BallSpec] = []
    for center, color_index in zip(centers, color_indices):
        speed = rng.uniform(38.0, 72.0)
        direction = rng.uniform(0.0, 2.0 * math.pi)
        angular_speed = rng.uniform(0.55, 1.8)
        balls.append(
            BallSpec(
                position=center,
                velocity=(speed * math.cos(direction), speed * math.sin(direction)),
                angular_velocity=angular_speed if rng.random() < 0.5 else -angular_speed,
                color_index=color_index,
            )
        )
    return balls


def make_space(
    specs: list[BallSpec], collisions_enabled: bool
) -> tuple[pymunk.Space, list[pymunk.Body]]:
    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    space.damping = 1.0
    space.iterations = 20
    space.sleep_time_threshold = math.inf

    margin = 2.0
    corners = (
        ((margin, margin), (IMAGE_SIZE - margin, margin)),
        ((margin, IMAGE_SIZE - margin), (IMAGE_SIZE - margin, IMAGE_SIZE - margin)),
        ((margin, margin), (margin, IMAGE_SIZE - margin)),
        ((IMAGE_SIZE - margin, margin), (IMAGE_SIZE - margin, IMAGE_SIZE - margin)),
    )
    walls = [pymunk.Segment(space.static_body, start, stop, 1.0) for start, stop in corners]
    for wall in walls:
        wall.elasticity = 0.98
        wall.friction = 0.05
        wall.filter = pymunk.ShapeFilter(categories=WALL_CATEGORY, mask=BALL_CATEGORY)
    space.add(*walls)

    mass = math.pi * RADIUS**2 / 1_000.0
    moment = pymunk.moment_for_circle(mass, 0.0, RADIUS)
    bodies: list[pymunk.Body] = []
    ball_mask = WALL_CATEGORY | (BALL_CATEGORY if collisions_enabled else 0)
    for spec in specs:
        body = pymunk.Body(mass, moment)
        body.position = spec.position
        body.velocity = spec.velocity
        body.angular_velocity = spec.angular_velocity
        shape = pymunk.Circle(body, RADIUS)
        shape.elasticity = 0.94
        shape.friction = 0.08
        shape.filter = pymunk.ShapeFilter(categories=BALL_CATEGORY, mask=ball_mask)
        space.add(body, shape)
        bodies.append(body)
    return space, bodies


def simulate(
    specs: list[BallSpec],
    renderer: SubpixelCircleRenderer,
    collisions_enabled: bool,
) -> tuple[torch.Tensor, int]:
    space, bodies = make_space(specs, collisions_enabled)
    color_indices = [spec.color_index for spec in specs]
    substeps = PHYSICS_HZ // FPS
    frames: list[torch.Tensor] = []
    collision_entries = 0
    touching: set[tuple[int, int]] = set()
    for frame_index in range(FRAMES):
        if frame_index:
            for _ in range(substeps):
                space.step(1.0 / PHYSICS_HZ)
                if collisions_enabled and len(bodies) > 1:
                    now_touching = {
                        (left, right)
                        for left in range(len(bodies))
                        for right in range(left + 1, len(bodies))
                        if bodies[left].position.get_distance(bodies[right].position)
                        <= 2.0 * RADIUS + 0.5
                    }
                    collision_entries += len(now_touching - touching)
                    touching = now_touching
        positions = [(float(body.position.x), float(body.position.y)) for body in bodies]
        frames.append(renderer.render(positions, color_indices, y_up=True))
    return torch.stack(frames), collision_entries


def simulate_color_switch_pair(
    specs: list[BallSpec], renderer: SubpixelCircleRenderer
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Render one trajectory twice, swapping ball colors on each new contact."""
    space, bodies = make_space(specs, collisions_enabled=True)
    standard_colors = [spec.color_index for spec in specs]
    switched_colors = standard_colors.copy()
    substeps = PHYSICS_HZ // FPS
    standard_frames: list[torch.Tensor] = []
    switched_frames: list[torch.Tensor] = []
    collision_entries = 0
    touching: set[tuple[int, int]] = set()
    for frame_index in range(FRAMES):
        if frame_index:
            for _ in range(substeps):
                space.step(1.0 / PHYSICS_HZ)
                now_touching = {
                    (left, right)
                    for left in range(len(bodies))
                    for right in range(left + 1, len(bodies))
                    if bodies[left].position.get_distance(bodies[right].position)
                    <= 2.0 * RADIUS + 0.5
                }
                new_contacts = sorted(now_touching - touching)
                collision_entries += len(new_contacts)
                for left, right in new_contacts:
                    switched_colors[left], switched_colors[right] = (
                        switched_colors[right],
                        switched_colors[left],
                    )
                touching = now_touching
        positions = [(float(body.position.x), float(body.position.y)) for body in bodies]
        standard_frames.append(renderer.render(positions, standard_colors, y_up=True))
        switched_frames.append(renderer.render(positions, switched_colors, y_up=True))
    return torch.stack(standard_frames), torch.stack(switched_frames), collision_entries


def load_autoencoder(path: Path, device: torch.device) -> FSQAutoencoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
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
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def encode_frames(
    model: FSQAutoencoder,
    frames: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    chunks: list[torch.Tensor] = []
    for start in range(0, frames.shape[0], batch_size):
        batch = frames[start : start + batch_size].to(
            device=device, dtype=torch.float32, memory_format=torch.channels_last
        )
        batch.mul_(1.0 / 255.0)
        _quantized, indices, _raw = model.encode(batch)
        chunks.append(indices.cpu())
    return torch.cat(chunks).numpy().astype(np.int32, copy=False)


def make_document(frame_codes: np.ndarray) -> np.ndarray:
    if frame_codes.shape != (FRAMES, 8, 8):
        raise ValueError(f"unexpected frame-code shape {frame_codes.shape}")
    document = np.empty(DOCUMENT_TOKENS, dtype=np.int32)
    document[0] = BOS_TOKEN_ID
    payload = document[1:-1].reshape(FRAMES, FRAME_STRIDE)
    payload[:, 0] = FRAME_START_TOKEN_ID
    payload[:, 1:] = frame_codes.reshape(FRAMES, TOKENS_PER_FRAME)
    document[-1] = EOS_TOKEN_ID
    return document


def score_pair(model: object, documents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inputs = mx.array(documents[:, :-1], dtype=mx.int32)
    targets_np = documents[:, 1:]
    targets = mx.array(targets_np, dtype=mx.int32)
    logits = model(inputs)
    selected = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    nll = mx.logsumexp(logits, axis=-1) - selected
    mx.eval(nll)
    result = np.asarray(nll, dtype=np.float64)
    del logits, selected, nll, inputs, targets
    mx.clear_cache()
    return result, targets_np


def summarize_nll(nll: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    selected = nll[mask]
    mean_nll = float(selected.mean())
    return {
        "tokens": int(selected.size),
        "mean_nll": mean_nll,
        "perplexity": float(math.exp(mean_nll)),
    }


def paired_summary(values: np.ndarray, intervention_name: str) -> dict[str, float]:
    standard = values[:, 0]
    intervention = values[:, 1]
    delta = intervention - standard
    rng = np.random.default_rng(20260719)
    bootstrap = np.empty(10_000, dtype=np.float64)
    for index in range(bootstrap.size):
        sample = rng.integers(0, delta.size, size=delta.size)
        bootstrap[index] = delta[sample].mean()
    return {
        "standard_mean_nll": float(standard.mean()),
        "standard_geometric_mean_ppl": float(math.exp(standard.mean())),
        f"{intervention_name}_mean_nll": float(intervention.mean()),
        f"{intervention_name}_geometric_mean_ppl": float(math.exp(intervention.mean())),
        f"{intervention_name}_minus_standard_mean_nll": float(delta.mean()),
        f"{intervention_name}_over_standard_ppl_ratio": float(math.exp(delta.mean())),
        f"{intervention_name}_higher_fraction": float((delta > 0).mean()),
        "paired_delta_nll_bootstrap_95ci": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
    }


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.pairs < 1:
        raise ValueError("--pairs must be positive")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ encoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    renderer = SubpixelCircleRenderer(radius=RADIUS)

    paired_codes: list[np.ndarray] = []
    scene_rows: list[dict[str, object]] = []
    generation_started = time.perf_counter()
    for pair_index in range(args.pairs):
        specs = sample_scene(args.seed, pair_index)
        if args.intervention == "collision_disabled":
            standard_frames, collision_entries = simulate(specs, renderer, True)
            intervention_frames, _ = simulate(specs, renderer, False)
        else:
            standard_frames, intervention_frames, collision_entries = (
                simulate_color_switch_pair(specs, renderer)
            )
        if not torch.equal(standard_frames[0], intervention_frames[0]):
            raise RuntimeError("paired simulations do not share an identical first frame")
        frames = torch.cat([standard_frames, intervention_frames])
        codes = encode_frames(autoencoder, frames, device, args.encode_batch_size)
        standard_codes = codes[:FRAMES]
        intervention_codes = codes[FRAMES:]
        divergent = np.any(
            standard_codes.reshape(FRAMES, -1)
            != intervention_codes.reshape(FRAMES, -1),
            axis=1,
        )
        divergent_indices = np.flatnonzero(divergent)
        paired_codes.append(np.stack([standard_codes, intervention_codes]))
        scene_rows.append(
            {
                "pair_index": pair_index,
                "ball_count": len(specs),
                "colors": [COLOR_NAMES[spec.color_index] for spec in specs],
                "collision_entries": collision_entries,
                "first_divergent_frame": (
                    int(divergent_indices[0]) if divergent_indices.size else None
                ),
                "divergent_frames": int(divergent.sum()),
            }
        )
        print(
            json.dumps(
                {
                    "event": "encoded_pair",
                    "pair": pair_index + 1,
                    "total_pairs": args.pairs,
                    **scene_rows[-1],
                }
            ),
            flush=True,
        )

    codes_array = np.stack(paired_codes)
    np.savez_compressed(output_dir / "paired_codes.npz", codes=codes_array)
    generation_and_encoding_seconds = time.perf_counter() - generation_started
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    transformer, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")

    pair_nll: list[np.ndarray] = []
    all_nll: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    scoring_started = time.perf_counter()
    target_positions = np.arange(1, DOCUMENT_TOKENS)
    visual_position_mask = target_positions >= 2
    future_visual_position_mask = target_positions >= 67
    for pair_index, pair_codes in enumerate(codes_array):
        documents = np.stack([make_document(pair_codes[0]), make_document(pair_codes[1])])
        nll, targets = score_pair(transformer, documents)
        visual_mask = (targets < FSQ_CODEBOOK_SIZE) & visual_position_mask[None, :]
        future_mask = (targets < FSQ_CODEBOOK_SIZE) & future_visual_position_mask[None, :]
        pair_nll.append(
            np.stack(
                [
                    nll.mean(axis=1),
                    np.asarray([nll[row][visual_mask[row]].mean() for row in range(2)]),
                    np.asarray([nll[row][future_mask[row]].mean() for row in range(2)]),
                ],
                axis=1,
            )
        )
        all_nll.append(nll)
        all_targets.append(targets)
        print(
            json.dumps(
                {
                    "event": "scored_pair",
                    "pair": pair_index + 1,
                    "total_pairs": args.pairs,
                    "standard_visual_ppl": float(
                        math.exp(pair_nll[-1][0, 1])
                    ),
                    f"{args.intervention}_visual_ppl": float(
                        math.exp(pair_nll[-1][1, 1])
                    ),
                }
            ),
            flush=True,
        )

    pair_nll_array = np.stack(pair_nll)
    nll_array = np.stack(all_nll)
    targets_array = np.stack(all_targets)
    # pair, variant, metric where metric = all, visual, future_visual.
    metric_names = ("all_tokens", "visual_tokens", "future_visual_tokens")
    paired_metrics = {
        name: paired_summary(
            pair_nll_array[:, :, metric_index], args.intervention
        )
        for metric_index, name in enumerate(metric_names)
    }
    collision_active = np.asarray([row["collision_entries"] > 0 for row in scene_rows])
    active_metrics = {
        name: paired_summary(
            pair_nll_array[collision_active, :, metric_index], args.intervention
        )
        for metric_index, name in enumerate(metric_names)
    }

    variant_names = ("standard", args.intervention)
    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    positions = target_positions[None, None, :]
    for variant_index, variant_name in enumerate(variant_names):
        variant_nll = nll_array[:, variant_index]
        variant_targets = targets_array[:, variant_index]
        aggregate[variant_name] = {
            "all_tokens": summarize_nll(
                variant_nll, np.ones(variant_nll.shape, dtype=bool)
            ),
            "visual_tokens": summarize_nll(
                variant_nll,
                (variant_targets < FSQ_CODEBOOK_SIZE) & (positions[:, 0, :] >= 2),
            ),
            "future_visual_tokens": summarize_nll(
                variant_nll,
                (variant_targets < FSQ_CODEBOOK_SIZE) & (positions[:, 0, :] >= 67),
            ),
        }

    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "pairs": args.pairs,
        "videos": 2 * args.pairs,
        "intervention": args.intervention,
        "paired_design": (
            "identical initial positions, velocities, colors, wall collisions, and render settings; "
            + (
                "only ball-ball collision filtering differs"
                if args.intervention == "collision_disabled"
                else "both videos share exactly the same bouncing geometry, while the intervention "
                "swaps the two balls' colors at each new ball-ball contact"
            )
        ),
        "ball_count_distribution": "uniform_1_through_6",
        "collision_active_pairs": int(collision_active.sum()),
        "aggregate_token_weighted": aggregate,
        "paired_video_geometric_means": paired_metrics,
        "collision_active_paired_video_geometric_means": active_metrics,
        "scene_rows": scene_rows,
        "generation_and_encoding_seconds": generation_and_encoding_seconds,
        "transformer_scoring_seconds": time.perf_counter() - scoring_started,
        "artifacts": {
            "paired_codes": str(output_dir / "paired_codes.npz"),
            "results": str(output_dir / "results.json"),
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
