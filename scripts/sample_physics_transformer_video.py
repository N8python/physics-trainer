#!/usr/bin/env python3
"""Sample one grammar-valid physics video and decode its FSQ frame tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
from PIL import Image, ImageDraw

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20_260_718)
    parser.add_argument("--decode-batch-size", type=int, default=8)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--seed-six-balls",
        action="store_true",
        help="Condition generation on an encoded first frame containing all six colored balls.",
    )
    parser.add_argument(
        "--seed-six-balls-color",
        choices=COLOR_NAMES,
        help="Condition on six same-colored balls using the selected palette color.",
    )
    parser.add_argument(
        "--seed-ball-count",
        type=int,
        choices=range(1, 7),
        help="Condition on a specific number of balls instead of the six-ball default.",
    )
    parser.add_argument(
        "--seed-balls-color",
        choices=COLOR_NAMES,
        help="Give every ball in a custom-count seed the same palette color.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_step(model_path: Path) -> int | None:
    for part in reversed(model_path.parts):
        match = re.search(r"step[_-]?(\d+)", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def grammar_processor(
    tokens: mx.array, logits: mx.array, position_offset: int = 0
) -> mx.array:
    """Force structure tokens and forbid specials inside each 8x8 code grid."""
    next_position = position_offset + int(tokens.shape[0])
    token_ids = mx.arange(logits.shape[-1])
    # mlx_lm speculatively computes one unused token beyond max_tokens.
    if next_position >= DOCUMENT_TOKENS:
        return logits
    if next_position == DOCUMENT_TOKENS - 1:
        allowed = token_ids == EOS_TOKEN_ID
        return mx.where(allowed[None, :], logits, -float("inf"))
    if 1 <= next_position < DOCUMENT_TOKENS - 1 and (next_position - 1) % FRAME_STRIDE == 0:
        allowed = token_ids == FRAME_START_TOKEN_ID
        return mx.where(allowed[None, :], logits, -float("inf"))
    if 1 <= next_position < DOCUMENT_TOKENS - 1:
        allowed = token_ids < FSQ_CODEBOOK_SIZE
        return mx.where(allowed[None, :], logits, -float("inf"))
    raise RuntimeError(f"unexpected generation position {next_position}")


def make_ball_seed(
    seed: int, count: int = 6, same_color: str | None = None
) -> tuple[np.ndarray, dict[str, object]]:
    """Render one non-overlapping seed frame with distinct or repeated colors."""
    rng = random.Random(seed ^ 0x6BA11)
    radius = 16
    padding = radius + 4.0
    minimum_distance = 2.0 * radius + 4.0
    positions: list[tuple[float, float]] = []
    for _ in range(count):
        for _attempt in range(512):
            candidate = (
                rng.uniform(padding, IMAGE_SIZE - padding),
                rng.uniform(padding, IMAGE_SIZE - padding),
            )
            if all(
                math.hypot(candidate[0] - other[0], candidate[1] - other[1])
                >= minimum_distance
                for other in positions
            ):
                positions.append(candidate)
                break
        else:
            raise RuntimeError(f"could not place {count} non-overlapping seed circles")

    if same_color is None:
        color_indices = list(range(len(COLORS)))
        rng.shuffle(color_indices)
        color_indices = color_indices[:count]
    else:
        color_indices = [COLOR_NAMES.index(same_color)] * count
    frame = SubpixelCircleRenderer(radius=radius).render(positions, color_indices)
    array = frame.permute(1, 2, 0).numpy()
    scene = {
        "ball_count": count,
        "radius_pixels": radius,
        "positions_xy": [[float(x), float(y)] for x, y in positions],
        "colors": [COLOR_NAMES[index] for index in color_indices],
    }
    return array, scene


@torch.inference_mode()
def encode_seed_frame(frame: np.ndarray, checkpoint_path: Path) -> np.ndarray:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Encoding seed frame on {device}", flush=True)
    model, _checkpoint = load_autoencoder(checkpoint_path, device)
    image = (
        torch.from_numpy(frame.copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
        .mul_(1.0 / 255.0)
    )
    _quantized, indices, _raw = model.encode(image)
    codes = indices[0].cpu().numpy().astype(np.int32, copy=False)
    if codes.shape != (8, 8):
        raise RuntimeError(f"seed frame encoded to {codes.shape}, expected (8, 8)")
    return codes


def sample_document(
    model_path: Path,
    temperature: float,
    min_p: float,
    seed: int,
    prompt_tokens: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    print(f"Loading transformer from {model_path}", flush=True)
    model, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size: {config['vocab_size']}")
    if int(config["max_position_embeddings"]) < DOCUMENT_TOKENS:
        raise ValueError("checkpoint position limit is shorter than one video document")
    mx.random.seed(seed)
    sampler = make_sampler(temp=temperature, min_p=min_p)
    if prompt_tokens is None:
        prompt_tokens = np.asarray([BOS_TOKEN_ID], dtype=np.int32)
    if prompt_tokens.ndim != 1 or prompt_tokens.size >= DOCUMENT_TOKENS:
        raise ValueError(f"invalid prompt shape {prompt_tokens.shape}")
    prompt = mx.array(prompt_tokens, dtype=mx.int32)
    tokens_to_generate = DOCUMENT_TOKENS - int(prompt_tokens.size)
    # generate_step pre-fills all but the last prompt token before invoking a
    # logits processor, so its callback token history is prompt_length - 1
    # positions shorter than the absolute document position.
    position_offset = int(prompt_tokens.size) - 1
    generated: list[int] = []
    started = time.perf_counter()
    for generated_count, (token, _logprobs) in enumerate(
        generate_step(
            prompt,
            model,
            max_tokens=tokens_to_generate,
            sampler=sampler,
            logits_processors=[
                lambda tokens, logits: grammar_processor(tokens, logits, position_offset)
            ],
        ),
        start=1,
    ):
        generated.append(int(token))
        document_tokens_so_far = int(prompt_tokens.size) + generated_count
        if generated_count % (8 * FRAME_STRIDE) == 0 or generated_count == tokens_to_generate:
            elapsed = time.perf_counter() - started
            print(
                json.dumps(
                    {
                        "event": "sampling",
                        "generated_tokens": generated_count,
                        "total_tokens": tokens_to_generate,
                        "frames_completed": min(
                            FRAMES, max(0, (document_tokens_so_far - 1) // FRAME_STRIDE)
                        ),
                        "tokens_per_second": generated_count / max(elapsed, 1e-9),
                    }
                ),
                flush=True,
            )
    elapsed = time.perf_counter() - started
    document = np.asarray([*prompt_tokens.tolist(), *generated], dtype=np.int32)
    if document.shape != (DOCUMENT_TOKENS,):
        raise RuntimeError(f"sampled {document.size} document tokens, expected {DOCUMENT_TOKENS}")
    if document[0] != BOS_TOKEN_ID or document[-1] != EOS_TOKEN_ID:
        raise RuntimeError("sample does not have the expected BOS/EOS boundary")
    return document, elapsed


def extract_frame_codes(document: np.ndarray) -> np.ndarray:
    frames = []
    for frame_index in range(FRAMES):
        frame_start = 1 + frame_index * FRAME_STRIDE
        if document[frame_start] != FRAME_START_TOKEN_ID:
            raise RuntimeError(f"missing frame delimiter at frame {frame_index}")
        codes = document[frame_start + 1 : frame_start + 1 + TOKENS_PER_FRAME]
        if np.any(codes < 0) or np.any(codes >= FSQ_CODEBOOK_SIZE):
            raise RuntimeError(f"invalid FSQ code in frame {frame_index}")
        frames.append(codes.reshape(8, 8))
    return np.stack(frames)


def load_autoencoder(path: Path, device: torch.device) -> tuple[FSQAutoencoder, dict]:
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
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def decode_frames(
    frame_codes: np.ndarray,
    checkpoint_path: Path,
    batch_size: int,
) -> tuple[np.ndarray, dict, float]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ decoder on {device}", flush=True)
    model, checkpoint = load_autoencoder(checkpoint_path, device)
    indices = torch.from_numpy(frame_codes.astype(np.int64, copy=False))
    decoded: list[torch.Tensor] = []
    started = time.perf_counter()
    for start in range(0, FRAMES, batch_size):
        stop = min(FRAMES, start + batch_size)
        batch_indices = indices[start:stop].to(device)
        quantized = model.quantizer.indices_to_codes(batch_indices).permute(0, 3, 1, 2)
        images = torch.sigmoid(model.decode(quantized)).cpu()
        decoded.append(images)
        print(
            json.dumps({"event": "decoding", "frames_completed": stop, "total_frames": FRAMES}),
            flush=True,
        )
    elapsed = time.perf_counter() - started
    images = torch.cat(decoded).clamp(0.0, 1.0).mul(255).round().byte()
    arrays = images.permute(0, 2, 3, 1).numpy()
    return arrays, checkpoint, elapsed


def write_media(
    arrays: np.ndarray,
    output_dir: Path,
    fps: int,
    temperature: float,
    min_p: float,
) -> tuple[Path, Path]:
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for frame_index, array in enumerate(arrays):
        Image.fromarray(array, mode="RGB").save(
            frames_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )

    thumb_size = 128
    contact = Image.new("RGB", (8 * thumb_size, 8 * thumb_size), "white")
    draw = ImageDraw.Draw(contact)
    for frame_index, array in enumerate(arrays):
        thumb = Image.fromarray(array, mode="RGB").resize(
            (thumb_size, thumb_size), Image.Resampling.LANCZOS
        )
        x = (frame_index % 8) * thumb_size
        y = (frame_index // 8) * thumb_size
        contact.paste(thumb, (x, y))
        draw.rectangle((x, y, x + 24, y + 13), fill="white")
        draw.text((x + 2, y + 1), str(frame_index), fill="black")
    contact_path = output_dir / "contact_sheet.png"
    contact.save(contact_path)

    video_path = output_dir / (
        f"generated_physics_temp{temperature:g}_minp{min_p:g}.mp4"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%03d.png"),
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
            str(video_path),
        ],
        check=True,
    )
    return video_path, contact_path


def main() -> None:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_tokens = np.asarray([BOS_TOKEN_ID], dtype=np.int32)
    conditioning: dict[str, object] = {"kind": "bos_only"}
    original_seed_frame: np.ndarray | None = None
    custom_seed_requested = (
        args.seed_ball_count is not None or args.seed_balls_color is not None
    )
    if (
        args.seed_six_balls
        or args.seed_six_balls_color is not None
        or custom_seed_requested
    ):
        seed_count = args.seed_ball_count if args.seed_ball_count is not None else 6
        seed_color = (
            args.seed_balls_color
            if args.seed_balls_color is not None
            else args.seed_six_balls_color
        )
        original_seed_frame, seed_scene = make_ball_seed(
            args.seed, seed_count, seed_color
        )
        seed_codes = encode_seed_frame(original_seed_frame, fsq_checkpoint)
        prompt_tokens = np.asarray(
            [BOS_TOKEN_ID, FRAME_START_TOKEN_ID, *seed_codes.reshape(-1).tolist()],
            dtype=np.int32,
        )
        Image.fromarray(original_seed_frame).save(output_dir / "seed_frame_original.png")
        np.save(output_dir / "seed_frame_codes.npy", seed_codes)
        conditioning = {
            "kind": (
                "encoded_same_color_ball_first_frame"
                if seed_color is not None
                else "encoded_distinct_color_ball_first_frame"
            ),
            "prompt_length": int(prompt_tokens.size),
            "seed_frame_original": str(output_dir / "seed_frame_original.png"),
            "seed_frame_codes": str(output_dir / "seed_frame_codes.npy"),
            "scene": seed_scene,
        }

    document, sampling_seconds = sample_document(
        model_path, args.temperature, args.min_p, args.seed, prompt_tokens
    )
    frame_codes = extract_frame_codes(document)
    np.save(output_dir / "document_tokens.npy", document)
    np.save(output_dir / "frame_codes.npy", frame_codes)

    arrays, fsq_payload, decoding_seconds = decode_frames(
        frame_codes, fsq_checkpoint, args.decode_batch_size
    )
    video_path, contact_path = write_media(
        arrays, output_dir, args.fps, args.temperature, args.min_p
    )
    if original_seed_frame is not None:
        comparison = Image.new("RGB", (2 * IMAGE_SIZE, IMAGE_SIZE), "white")
        comparison.paste(Image.fromarray(original_seed_frame), (0, 0))
        comparison.paste(Image.fromarray(arrays[0]), (IMAGE_SIZE, 0))
        comparison.save(output_dir / "seed_original_vs_decoded.png")

    token_changes = (frame_codes[1:] != frame_codes[:-1]).reshape(FRAMES - 1, -1).sum(1)
    metadata = {
        "transformer_checkpoint": str(model_path),
        "transformer_model_sha256": sha256(model_path / "model.safetensors"),
        "transformer_step": checkpoint_step(model_path),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "fsq_checkpoint_epoch": int(fsq_payload["epoch"]) + 1,
        "fsq_checkpoint_global_step": int(fsq_payload["global_step"]),
        "sampling": {
            "temperature": args.temperature,
            "min_p": args.min_p,
            "seed": args.seed,
            "prompt_length": int(prompt_tokens.size),
            "generated_tokens": DOCUMENT_TOKENS - int(prompt_tokens.size),
            "grammar": "force 64 FRAME_START tokens and final EOS; sample FSQ code IDs only",
        },
        "conditioning": conditioning,
        "document_tokens": int(document.size),
        "frame_count": FRAMES,
        "fps": args.fps,
        "duration_seconds": FRAMES / args.fps,
        "unique_fsq_codes": int(np.unique(frame_codes).size),
        "mean_changed_tokens_between_frames": float(token_changes.mean()),
        "sampling_seconds": sampling_seconds,
        "sampling_tokens_per_second": (
            DOCUMENT_TOKENS - int(prompt_tokens.size)
        ) / sampling_seconds,
        "decoding_seconds": decoding_seconds,
        "video": str(video_path),
        "contact_sheet": str(contact_path),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "done", **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
