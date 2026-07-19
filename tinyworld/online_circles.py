"""Fast, storage-free generation of fixed-radius colored-circle images."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


IMAGE_SIZE = 256
COUNT_WEIGHTS = (1, 30, 20, 20, 10, 10, 9)
COUNT_BUCKET = tuple(
    count for count, weight in enumerate(COUNT_WEIGHTS) for _ in range(weight)
)
COLORS = np.asarray(
    [
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 0),
        (255, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
    ],
    dtype=np.uint8,
)
COLOR_NAMES = ("red", "blue", "green", "yellow", "cyan", "magenta")
_SEED_STRIDE = 0x9E3779B97F4A7C15
_UINT64_MASK = (1 << 64) - 1


def _anti_aliased_circle_mask(radius: int, supersample: int) -> np.ndarray:
    """Integrate a radius-r circle over each pixel using a small subpixel grid."""
    padding = 1
    half_size = radius + padding
    coordinates = np.arange(-half_size, half_size + 1, dtype=np.float32)
    offsets = (np.arange(supersample, dtype=np.float32) + 0.5) / supersample - 0.5
    coverage = np.zeros((coordinates.size, coordinates.size), dtype=np.float32)
    for y_offset in offsets:
        y_squared = (coordinates[:, None] + y_offset) ** 2
        for x_offset in offsets:
            x_squared = (coordinates[None, :] + x_offset) ** 2
            coverage += y_squared + x_squared <= radius * radius
    coverage /= supersample * supersample
    return np.rint(coverage * 255.0).astype(np.uint8)


def _make_color_stamps(mask: np.ndarray) -> np.ndarray:
    alpha = mask.astype(np.uint32)[..., None]
    foreground = COLORS.astype(np.uint32)[:, None, None, :]
    stamps = (foreground * alpha[None] + 255 * (255 - alpha[None]) + 127) // 255
    return stamps.astype(np.uint8)


class OnlineCircleDataset(Dataset[Tensor]):
    """Generate fresh circle scenes while preserving the requested count mix.

    Stochastic datasets choose new positions and colors on every access. Fixed
    datasets derive their randomness from `(seed, index)`, making validation
    stable without storing any rendered images.
    """

    def __init__(
        self,
        length: int,
        radius: int = 16,
        seed: int = 20_260_717,
        stochastic: bool = True,
        supersample: int = 4,
        object_gap: int = 3,
    ) -> None:
        if length < 1:
            raise ValueError("dataset length must be positive")
        if radius < 1 or radius >= IMAGE_SIZE // 2:
            raise ValueError("circle radius must fit inside the image")
        if supersample < 1:
            raise ValueError("supersample must be positive")
        self.length = int(length)
        self.radius = int(radius)
        self.seed = int(seed)
        self.stochastic = bool(stochastic)
        self.object_gap = int(object_gap)
        self.mask = _anti_aliased_circle_mask(self.radius, supersample)
        self.mask_nonzero = self.mask > 0
        self.stamps = _make_color_stamps(self.mask)
        self.half_stamp = self.mask.shape[0] // 2

        schedule = [COUNT_BUCKET[index % len(COUNT_BUCKET)] for index in range(self.length)]
        random.Random(self.seed ^ 0xD1B54A32D192ED03).shuffle(schedule)
        self.count_schedule = tuple(schedule)

    def __len__(self) -> int:
        return self.length

    def _rng(self, index: int) -> Any:
        if self.stochastic:
            # DataLoader workers seed the module RNG independently. Persistent
            # workers then continue the streams across epochs, so samples do not
            # repeat when the sampler revisits an index.
            return random
        sample_seed = (self.seed + index * _SEED_STRIDE) & _UINT64_MASK
        return random.Random(sample_seed)

    def _place_centers(self, rng: Any, count: int) -> list[tuple[int, int]]:
        if count == 0:
            return []
        low = self.half_stamp
        high = IMAGE_SIZE - self.half_stamp - 1
        minimum_distance_squared = (2 * self.radius + self.object_gap) ** 2
        for _scene_attempt in range(32):
            centers: list[tuple[int, int]] = []
            for _shape_index in range(count):
                for _position_attempt in range(256):
                    center = (rng.randint(low, high), rng.randint(low, high))
                    if all(
                        (center[0] - other[0]) ** 2 + (center[1] - other[1]) ** 2
                        >= minimum_distance_squared
                        for other in centers
                    ):
                        centers.append(center)
                        break
                else:
                    break
            if len(centers) == count:
                return centers
        raise RuntimeError(f"could not place {count} fixed-radius circles")

    def specification(self, index: int) -> dict[str, Any]:
        rng = self._rng(index)
        count = self.count_schedule[index]
        centers = self._place_centers(rng, count)
        color_indices = rng.sample(range(len(COLORS)), count)
        return {
            "count": count,
            "centers": centers,
            "color_indices": color_indices,
            "colors": [COLOR_NAMES[color_index] for color_index in color_indices],
            "radius": self.radius,
        }

    def __getitem__(self, index: int) -> Tensor:
        specification = self.specification(index)
        image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
        for (center_x, center_y), color_index in zip(
            specification["centers"], specification["color_indices"]
        ):
            x_start = center_x - self.half_stamp
            y_start = center_y - self.half_stamp
            x_stop = x_start + self.mask.shape[1]
            y_stop = y_start + self.mask.shape[0]
            patch = image[y_start:y_stop, x_start:x_stop]
            np.copyto(
                patch,
                self.stamps[color_index],
                where=self.mask_nonzero[..., None],
            )
        return torch.from_numpy(image).permute(2, 0, 1)


def dataset_description(
    train_examples: int,
    val_examples: int,
    radius: int,
    supersample: int,
) -> dict[str, Any]:
    return {
        "mode": "on_the_fly_fixed_radius_circles",
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "image_dtype_from_workers": "uint8",
        "circle_radius_pixels": radius,
        "circle_supersample": supersample,
        "shape_count_weights_percent": list(COUNT_WEIGHTS),
        "colors": list(COLOR_NAMES),
        "colors_unique_within_image": True,
        "train_examples_per_epoch": train_examples,
        "validation_examples": val_examples,
        "training_samples_stochastic": True,
        "validation_samples_fixed_by_index": True,
        "images_written_to_disk": False,
    }
