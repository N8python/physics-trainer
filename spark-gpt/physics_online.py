"""Online rigid-ball videos and FSQ tokenization for physics language modeling.

Each deterministic document is generated from its global document index, so a
DDP run can resume at an arbitrary optimizer step without storing dataset RNG
state.  Frames are rendered in CPU workers while the fixed FSQ encoder runs in
batched inference on the local Spark GPU.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import pymunk
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

from tinyworld.fsq_autoencoder import Encoder, FSQ, FSQAutoencoderConfig
from tinyworld.online_circles import COLORS, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


FSQ_CODEBOOK_SIZE = 5**6
BOS_TOKEN_ID = FSQ_CODEBOOK_SIZE
EOS_TOKEN_ID = FSQ_CODEBOOK_SIZE + 1
PAD_TOKEN_ID = FSQ_CODEBOOK_SIZE + 2
FRAME_START_TOKEN_ID = FSQ_CODEBOOK_SIZE + 3
PHYSICS_VOCAB_SIZE = FSQ_CODEBOOK_SIZE + 4

FRAMES_PER_VIDEO = 64
TOKENS_PER_FRAME = 64
TOKENS_PER_DOCUMENT = 1 + FRAMES_PER_VIDEO * (1 + TOKENS_PER_FRAME) + 1
LOSS_TOKENS_PER_DOCUMENT = TOKENS_PER_DOCUMENT - 1

_UINT64_MASK = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(value: int) -> int:
    value = (value + _GOLDEN_GAMMA) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return value ^ (value >> 31)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PhysicsVideoConfig:
    frame_count: int = FRAMES_PER_VIDEO
    fps: int = 8
    physics_hz: int = 120
    radius: int = 16
    velocity_min: float = 38.0
    velocity_max: float = 72.0
    angular_velocity_min: float = 0.55
    angular_velocity_max: float = 1.8
    empty_probability: float = 0.005

    def validate(self) -> None:
        if self.frame_count != FRAMES_PER_VIDEO:
            raise ValueError(f"this tokenizer requires exactly {FRAMES_PER_VIDEO} frames")
        if self.fps <= 0 or self.physics_hz <= 0 or self.physics_hz % self.fps:
            raise ValueError("physics_hz must be a positive multiple of fps")
        if self.radius != 16:
            raise ValueError("the specialized FSQ encoder expects fixed 16-pixel circles")
        if not 0.0 <= self.empty_probability <= 1.0:
            raise ValueError("empty_probability must be in [0, 1]")


class OnlinePhysicsVideoDataset(Dataset[tuple[Tensor, int, int]]):
    """Map-style, deterministic online dataset sharded by DDP step and rank."""

    def __init__(
        self,
        *,
        steps: int,
        documents_per_batch: int,
        rank: int,
        world_size: int,
        seed: int,
        config: PhysicsVideoConfig,
    ) -> None:
        config.validate()
        if steps < 1 or documents_per_batch < 1:
            raise ValueError("steps and documents_per_batch must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.steps = int(steps)
        self.documents_per_batch = int(documents_per_batch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed) & _UINT64_MASK
        self.config = config
        self.renderer = SubpixelCircleRenderer(radius=config.radius)

    def __len__(self) -> int:
        return self.steps * self.documents_per_batch

    def _global_document_index(self, local_index: int) -> int:
        local_step, slot = divmod(local_index, self.documents_per_batch)
        return (
            (local_step * self.world_size + self.rank) * self.documents_per_batch
            + slot
        )

    def _is_empty(self, global_index: int) -> bool:
        probability = self.config.empty_probability
        if probability == 0.0:
            return False
        if probability == 1.0:
            return True
        denominator = round(1.0 / probability)
        if math.isclose(probability, 1.0 / denominator, rel_tol=0.0, abs_tol=1e-12):
            # Put exactly one empty document at a pseudorandom position in each
            # denominator-sized block. For p=.005 this is exactly 1 in 200,
            # while still avoiding a visible periodic slot in the stream.
            block, slot = divmod(global_index, denominator)
            empty_slot = _splitmix64(self.seed ^ _splitmix64(block)) % denominator
            return slot == empty_slot
        empty_draw = _splitmix64(self.seed ^ global_index ^ 0xD1B54A32D192ED03)
        return empty_draw / float(1 << 64) < probability

    def _place_centers(self, rng: random.Random, count: int) -> list[tuple[float, float]]:
        padding = self.config.radius + 4.0
        minimum_distance = 2.0 * self.config.radius + 4.0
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

    def _make_space(
        self, rng: random.Random, count: int
    ) -> tuple[pymunk.Space, list[pymunk.Body], list[int]]:
        config = self.config
        centers = self._place_centers(rng, count)
        color_indices = rng.sample(range(len(COLORS)), count)
        space = pymunk.Space()
        space.gravity = (0.0, 0.0)
        space.damping = 1.0
        space.iterations = 20
        space.sleep_time_threshold = math.inf

        wall_margin = 2.0
        walls = [
            pymunk.Segment(
                space.static_body,
                (wall_margin, wall_margin),
                (IMAGE_SIZE - wall_margin, wall_margin),
                1.0,
            ),
            pymunk.Segment(
                space.static_body,
                (wall_margin, IMAGE_SIZE - wall_margin),
                (IMAGE_SIZE - wall_margin, IMAGE_SIZE - wall_margin),
                1.0,
            ),
            pymunk.Segment(
                space.static_body,
                (wall_margin, wall_margin),
                (wall_margin, IMAGE_SIZE - wall_margin),
                1.0,
            ),
            pymunk.Segment(
                space.static_body,
                (IMAGE_SIZE - wall_margin, wall_margin),
                (IMAGE_SIZE - wall_margin, IMAGE_SIZE - wall_margin),
                1.0,
            ),
        ]
        for wall in walls:
            wall.elasticity = 0.98
            wall.friction = 0.05
        space.add(*walls)

        bodies: list[pymunk.Body] = []
        mass = math.pi * config.radius**2 / 1_000.0
        moment = pymunk.moment_for_circle(mass, 0.0, config.radius)
        for center in centers:
            body = pymunk.Body(mass, moment)
            body.position = center
            speed = rng.uniform(config.velocity_min, config.velocity_max)
            direction = rng.uniform(0.0, 2.0 * math.pi)
            body.velocity = (speed * math.cos(direction), speed * math.sin(direction))
            angular_speed = rng.uniform(
                config.angular_velocity_min, config.angular_velocity_max
            )
            body.angular_velocity = angular_speed if rng.random() < 0.5 else -angular_speed
            shape = pymunk.Circle(body, config.radius)
            shape.elasticity = 0.94
            shape.friction = 0.08
            space.add(body, shape)
            bodies.append(body)
        return space, bodies, color_indices

    def _video(self, rng: random.Random, count: int) -> Tensor:
        config = self.config
        space, bodies, color_indices = self._make_space(rng, count)
        substeps_per_frame = config.physics_hz // config.fps
        frames: list[Tensor] = []
        for frame_index in range(config.frame_count):
            if frame_index:
                for _ in range(substeps_per_frame):
                    space.step(1.0 / config.physics_hz)
            positions = [
                (float(body.position.x), float(body.position.y)) for body in bodies
            ]
            frames.append(self.renderer.render(positions, color_indices, y_up=True))
        return torch.stack(frames)

    def __getitem__(self, local_index: int) -> tuple[Tensor, int, int]:
        global_index = self._global_document_index(int(local_index))
        rng = random.Random(_splitmix64(self.seed ^ global_index))
        is_empty = self._is_empty(global_index)
        if is_empty:
            frames = torch.full(
                (self.config.frame_count, 3, IMAGE_SIZE, IMAGE_SIZE),
                255,
                dtype=torch.uint8,
            )
            return frames, 1, 0
        count = rng.randint(1, 6)
        return self._video(rng, count), 0, count

    def description(self) -> dict[str, Any]:
        probability = self.config.empty_probability
        denominator = round(1.0 / probability) if 0.0 < probability < 1.0 else None
        exact_block_sampling = denominator is not None and math.isclose(
            probability, 1.0 / denominator, rel_tol=0.0, abs_tol=1e-12
        )
        return {
            **asdict(self.config),
            "duration_seconds": self.config.frame_count / self.config.fps,
            "circle_count_distribution": "uniform_1_through_6_conditional_on_nonempty",
            "colors": [color.tolist() for color in COLORS],
            "colors_unique_within_video": True,
            "renderer": "cached_quarter_pixel_antialiased_circle_stamps",
            "online": True,
            "deterministic_key": "data_seed_and_global_document_index",
            "empty_sampling": (
                f"one_pseudorandom_slot_per_{denominator}_document_block"
                if exact_block_sampling
                else "deterministic_bernoulli_by_global_document_index"
            ),
        }


class FSQFrameTokenizer(nn.Module):
    """The trained encoder plus FSQ index conversion, without the decoder."""

    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device: torch.device,
        compile_encoder: bool,
    ) -> None:
        super().__init__()
        checkpoint_path = checkpoint_path.expanduser().resolve()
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
        if config.image_size != IMAGE_SIZE or config.latent_size != 8:
            raise ValueError(
                f"expected a 256px -> 8x8 FSQ checkpoint, got {config.image_size}px -> "
                f"{config.latent_size}x{config.latent_size}"
            )
        if config.levels != (5, 5, 5, 5, 5, 5):
            raise ValueError(f"expected six 5-level FSQ dimensions, got {config.levels}")

        encoder = Encoder(config)
        encoder_state = {
            key.removeprefix("encoder."): value
            for key, value in checkpoint["model"].items()
            if key.startswith("encoder.")
        }
        encoder.load_state_dict(encoder_state, strict=True)
        encoder.requires_grad_(False).eval().to(device=device, memory_format=torch.channels_last)
        self.encoder: nn.Module = (
            torch.compile(encoder, mode="default", dynamic=False)
            if compile_encoder
            else encoder
        )
        self.quantizer = FSQ(config.levels).requires_grad_(False).eval().to(device)
        self.checkpoint_path = checkpoint_path
        self.checkpoint_sha256 = file_sha256(checkpoint_path)
        self.checkpoint_epoch = int(checkpoint.get("epoch", -1)) + 1
        self.checkpoint_global_step = int(checkpoint.get("global_step", -1))
        self.config = config

    @torch.inference_mode()
    def forward(self, frames: Tensor) -> Tensor:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            raw = self.encoder(frames)
            _quantized, indices = self.quantizer(raw)
        return indices


@dataclass
class EncodedPhysicsBatch:
    input_ids: Tensor
    target_ids: Tensor
    position_ids: Tensor
    cu_seqlens: Tensor
    empty_documents: int
    ball_counts: Tensor
    cpu_wait_seconds: float
    encode_seconds: float


class OnlinePhysicsBatcher:
    """Prefetched CPU physics generation followed by GPU FSQ tokenization."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        steps_total: int,
        start_step: int,
        documents_per_batch: int,
        rank: int,
        world_size: int,
        data_seed: int,
        video_config: PhysicsVideoConfig,
        workers: int,
        prefetch_factor: int,
        encode_chunk_size: int,
        compile_encoder: bool,
        device: torch.device,
    ) -> None:
        if not 0 <= start_step <= steps_total:
            raise ValueError("start_step must be in [0, steps_total]")
        if encode_chunk_size < 1:
            raise ValueError("encode_chunk_size must be positive")
        total_frames = documents_per_batch * video_config.frame_count
        if total_frames % encode_chunk_size:
            raise ValueError(
                "documents_per_batch * frame_count must be divisible by encode_chunk_size "
                "to keep the compiled FSQ encoder shape static"
            )
        self.documents_per_batch = int(documents_per_batch)
        self.encode_chunk_size = int(encode_chunk_size)
        self.device = device
        self.dataset = OnlinePhysicsVideoDataset(
            steps=steps_total,
            documents_per_batch=documents_per_batch,
            rank=rank,
            world_size=world_size,
            seed=data_seed,
            config=video_config,
        )
        remaining_indices = range(
            start_step * documents_per_batch,
            steps_total * documents_per_batch,
        )
        subset = Subset(self.dataset, remaining_indices)
        loader_kwargs: dict[str, Any] = {
            "batch_size": documents_per_batch,
            "shuffle": False,
            "num_workers": workers,
            "pin_memory": True,
            "drop_last": True,
            "persistent_workers": workers > 0,
        }
        if workers > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        self.loader = DataLoader(subset, **loader_kwargs)
        self.iterator: Iterator = iter(self.loader)
        self.frame_tokenizer = FSQFrameTokenizer(
            checkpoint_path,
            device=device,
            compile_encoder=compile_encoder,
        )
        positions = torch.arange(
            LOSS_TOKENS_PER_DOCUMENT, device=device, dtype=torch.long
        )
        self.position_ids = positions.repeat(documents_per_batch)
        self.cu_seqlens = (
            torch.arange(documents_per_batch + 1, device=device, dtype=torch.int32)
            * LOSS_TOKENS_PER_DOCUMENT
        )
        self._validated_codes = False

    def next_batch(self) -> EncodedPhysicsBatch:
        wait_started = time.perf_counter()
        frames, empty_flags, ball_counts = next(self.iterator)
        cpu_wait_seconds = time.perf_counter() - wait_started
        if tuple(frames.shape[1:]) != (FRAMES_PER_VIDEO, 3, IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"unexpected physics batch shape: {tuple(frames.shape)}")

        encode_started = time.perf_counter()
        flat_frames = frames.flatten(0, 1)
        code_chunks: list[Tensor] = []
        for start in range(0, flat_frames.shape[0], self.encode_chunk_size):
            chunk = flat_frames[start : start + self.encode_chunk_size].to(
                self.device,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            chunk.mul_(1.0 / 255.0)
            code_chunks.append(self.frame_tokenizer(chunk))
        codes = torch.cat(code_chunks).flatten(1).view(
            self.documents_per_batch, FRAMES_PER_VIDEO, TOKENS_PER_FRAME
        )
        if not self._validated_codes:
            minimum = int(codes.min().item())
            maximum = int(codes.max().item())
            if minimum < 0 or maximum >= FSQ_CODEBOOK_SIZE:
                raise RuntimeError(f"FSQ token range [{minimum}, {maximum}] is invalid")
            self._validated_codes = True

        documents = torch.empty(
            (self.documents_per_batch, TOKENS_PER_DOCUMENT),
            dtype=torch.long,
            device=self.device,
        )
        documents[:, 0] = BOS_TOKEN_ID
        payload = documents[:, 1:-1].view(
            self.documents_per_batch, FRAMES_PER_VIDEO, TOKENS_PER_FRAME + 1
        )
        payload[:, :, 0] = FRAME_START_TOKEN_ID
        payload[:, :, 1:] = codes
        documents[:, -1] = EOS_TOKEN_ID
        input_ids = documents[:, :-1].reshape(-1)
        target_ids = documents[:, 1:].reshape(-1)
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - encode_started

        return EncodedPhysicsBatch(
            input_ids=input_ids,
            target_ids=target_ids,
            position_ids=self.position_ids,
            cu_seqlens=self.cu_seqlens,
            empty_documents=int(empty_flags.sum().item()),
            ball_counts=ball_counts,
            cpu_wait_seconds=cpu_wait_seconds,
            encode_seconds=encode_seconds,
        )

    def description(self) -> dict[str, Any]:
        tokenizer = self.frame_tokenizer
        return {
            "dataset": self.dataset.description(),
            "fsq_checkpoint": str(tokenizer.checkpoint_path),
            "fsq_checkpoint_sha256": tokenizer.checkpoint_sha256,
            "fsq_checkpoint_epoch": tokenizer.checkpoint_epoch,
            "fsq_checkpoint_global_step": tokenizer.checkpoint_global_step,
            "fsq_levels": list(tokenizer.config.levels),
            "fsq_latent_shape": [8, 8, 6],
            "codebook_size": FSQ_CODEBOOK_SIZE,
            "vocab_size": PHYSICS_VOCAB_SIZE,
            "tokens_per_frame": TOKENS_PER_FRAME,
            "tokens_per_document": TOKENS_PER_DOCUMENT,
            "loss_tokens_per_document": LOSS_TOKENS_PER_DOCUMENT,
            "sequence_format": "BOS (FRAME_START 64xFSQ_TOKEN) repeated 64 times EOS",
        }
