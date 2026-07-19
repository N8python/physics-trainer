"""On-the-fly mixed static/physics circle scenes for specialization training."""

from __future__ import annotations

import math
import random
from collections import OrderedDict
from typing import Any

import numpy as np
import pymunk
import torch
from torch import Tensor
from torch.utils.data import Dataset

from tinyworld.online_circles import COLORS, COLOR_NAMES, COUNT_BUCKET, IMAGE_SIZE


_SEED_STRIDE = 0x9E3779B97F4A7C15
_UINT64_MASK = (1 << 64) - 1


class SubpixelCircleRenderer:
    """Render fixed-radius circles with cached quarter-pixel antialiasing stamps."""

    def __init__(self, radius: int = 16, subpixel_phases: int = 4, supersample: int = 4) -> None:
        self.radius = int(radius)
        self.subpixel_phases = int(subpixel_phases)
        self.supersample = int(supersample)
        self.half_stamp = self.radius + 2
        coordinates = np.arange(-self.half_stamp, self.half_stamp + 1, dtype=np.float32)
        offsets = (np.arange(self.supersample, dtype=np.float32) + 0.5) / self.supersample - 0.5
        masks = []
        stamps = []
        for y_phase_index in range(self.subpixel_phases):
            row_masks = []
            row_stamps = []
            y_phase = y_phase_index / self.subpixel_phases
            for x_phase_index in range(self.subpixel_phases):
                x_phase = x_phase_index / self.subpixel_phases
                coverage = np.zeros((coordinates.size, coordinates.size), dtype=np.float32)
                for y_offset in offsets:
                    y_squared = (coordinates[:, None] + y_offset - y_phase) ** 2
                    for x_offset in offsets:
                        x_squared = (coordinates[None, :] + x_offset - x_phase) ** 2
                        coverage += y_squared + x_squared <= self.radius * self.radius
                mask = np.rint(coverage * (255.0 / self.supersample**2)).astype(np.uint8)
                alpha = mask.astype(np.uint32)[..., None]
                foreground = COLORS.astype(np.uint32)[:, None, None, :]
                color_stamps = (
                    foreground * alpha[None] + 255 * (255 - alpha[None]) + 127
                ) // 255
                row_masks.append(mask > 0)
                row_stamps.append(color_stamps.astype(np.uint8))
            masks.append(row_masks)
            stamps.append(row_stamps)
        self.masks = np.asarray(masks)
        self.stamps = np.asarray(stamps)

    def render(
        self,
        positions: list[tuple[float, float]],
        color_indices: list[int],
        y_up: bool = False,
    ) -> Tensor:
        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
        for (position_x, position_y), color_index in zip(positions, color_indices):
            if y_up:
                position_y = IMAGE_SIZE - position_y
            anchor_x = math.floor(position_x)
            anchor_y = math.floor(position_y)
            x_phase = int(round((position_x - anchor_x) * self.subpixel_phases))
            y_phase = int(round((position_y - anchor_y) * self.subpixel_phases))
            if x_phase == self.subpixel_phases:
                anchor_x += 1
                x_phase = 0
            if y_phase == self.subpixel_phases:
                anchor_y += 1
                y_phase = 0
            x_start = anchor_x - self.half_stamp
            y_start = anchor_y - self.half_stamp
            x_stop = x_start + self.masks.shape[-1]
            y_stop = y_start + self.masks.shape[-2]
            if x_start < 0 or y_start < 0 or x_stop > IMAGE_SIZE or y_stop > IMAGE_SIZE:
                raise RuntimeError(f"circle stamp outside image at {(position_x, position_y)}")
            patch = image[y_start:y_stop, x_start:x_stop]
            np.copyto(
                patch,
                self.stamps[y_phase, x_phase, color_index],
                where=self.masks[y_phase, x_phase][..., None],
            )
        return torch.from_numpy(image).permute(2, 0, 1)


class PhysicsMixedCircleDataset(Dataset[Tensor]):
    """Yield four physics frames and one original-distribution image per group."""

    group_size = 5
    physics_frames_per_group = 4

    def __init__(
        self,
        length: int,
        radius: int = 16,
        seed: int = 20_260_717,
        stochastic: bool = True,
        duration_seconds: float = 8.0,
        physics_hz: int = 120,
        velocity_min: float = 38.0,
        velocity_max: float = 72.0,
    ) -> None:
        if length < 1 or length % self.group_size:
            raise ValueError(f"dataset length must be a positive multiple of {self.group_size}")
        if duration_seconds <= 0 or physics_hz <= 0:
            raise ValueError("duration and physics-hz must be positive")
        self.length = int(length)
        self.radius = int(radius)
        self.seed = int(seed)
        self.stochastic = bool(stochastic)
        self.duration_seconds = float(duration_seconds)
        self.physics_hz = int(physics_hz)
        self.velocity_min = float(velocity_min)
        self.velocity_max = float(velocity_max)
        self.renderer = SubpixelCircleRenderer(radius=self.radius)
        self._training_buffer: list[Tensor] = []
        self._validation_cache: OrderedDict[int, list[Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return self.length

    def _place_centers(self, rng: Any, count: int) -> list[tuple[float, float]]:
        padding = self.radius + 4.0
        minimum_distance = 2.0 * self.radius + 4.0
        for _scene_attempt in range(64):
            centers: list[tuple[float, float]] = []
            for _shape_index in range(count):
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
        raise RuntimeError(f"could not place {count} circles")

    def _static_image(self, rng: Any) -> Tensor:
        count = COUNT_BUCKET[rng.randrange(len(COUNT_BUCKET))]
        positions = self._place_centers(rng, count)
        color_indices = rng.sample(range(len(COLORS)), count)
        return self.renderer.render(positions, color_indices)

    def _physics_frames(self, rng: Any) -> list[Tensor]:
        count = rng.randint(1, 6)
        centers = self._place_centers(rng, count)
        color_indices = rng.sample(range(len(COLORS)), count)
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

        bodies: list[pymunk.Body] = []
        mass = math.pi * self.radius**2 / 1_000.0
        moment = pymunk.moment_for_circle(mass, 0.0, self.radius)
        for center in centers:
            body = pymunk.Body(mass, moment)
            body.position = center
            speed = rng.uniform(self.velocity_min, self.velocity_max)
            direction = rng.uniform(0.0, 2.0 * math.pi)
            body.velocity = (speed * math.cos(direction), speed * math.sin(direction))
            shape = pymunk.Circle(body, self.radius)
            shape.elasticity = 0.94
            shape.friction = 0.08
            space.add(body, shape)
            bodies.append(body)

        total_steps = int(round(self.duration_seconds * self.physics_hz))
        sample_steps = sorted(rng.sample(range(total_steps), self.physics_frames_per_group))
        frames: list[Tensor] = []
        current_step = 0
        for sample_step in sample_steps:
            while current_step < sample_step:
                space.step(1.0 / self.physics_hz)
                current_step += 1
            positions = [(float(body.position.x), float(body.position.y)) for body in bodies]
            frames.append(self.renderer.render(positions, color_indices, y_up=True))
        return frames

    def _generate_group(self, rng: Any) -> list[Tensor]:
        images = self._physics_frames(rng)
        images.append(self._static_image(rng))
        rng.shuffle(images)
        return images

    def __getitem__(self, index: int) -> Tensor:
        if self.stochastic:
            if not self._training_buffer:
                self._training_buffer = self._generate_group(random)
            return self._training_buffer.pop()

        group_index, slot = divmod(index, self.group_size)
        if group_index not in self._validation_cache:
            group_seed = (self.seed + group_index * _SEED_STRIDE) & _UINT64_MASK
            self._validation_cache[group_index] = self._generate_group(random.Random(group_seed))
            if len(self._validation_cache) > 8:
                self._validation_cache.popitem(last=False)
        else:
            self._validation_cache.move_to_end(group_index)
        return self._validation_cache[group_index][slot]


def dataset_description(
    train_examples: int,
    validation_examples: int,
    radius: int,
    duration_seconds: float,
    physics_hz: int,
) -> dict[str, Any]:
    return {
        "mode": "on_the_fly_physics_mix_fixed_radius_circles",
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "image_dtype_from_workers": "uint8",
        "circle_radius_pixels": radius,
        "training_mix": {"original_static_fraction": 0.2, "physics_frame_fraction": 0.8},
        "physics_circle_count_distribution": "uniform_1_through_6",
        "physics_frames_per_simulation": 4,
        "physics_duration_seconds": duration_seconds,
        "physics_hz": physics_hz,
        "physics_frame_times": "four_unique_uniform_random_steps_sorted",
        "colors": list(COLOR_NAMES),
        "colors_unique_within_image": True,
        "train_examples_per_epoch": train_examples,
        "validation_examples": validation_examples,
        "training_samples_stochastic": True,
        "validation_samples_fixed_by_group": True,
        "images_written_to_disk": False,
        "renderer": "cached_quarter_pixel_antialiased_circle_stamps",
    }
