#!/usr/bin/env python3
"""Create smooth/teleport ball videos and compare transformer perplexity."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx_lm import load
from PIL import Image

from evaluate_collision_ppl import (
    DOCUMENT_TOKENS,
    FPS,
    FRAMES,
    FSQ_CODEBOOK_SIZE,
    RADIUS,
    encode_frames,
    load_autoencoder,
    make_document,
    score_pair,
    sha256,
)
from tinyworld.online_circles import COLOR_NAMES, IMAGE_SIZE
from tinyworld.online_physics_circles import SubpixelCircleRenderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--color", choices=COLOR_NAMES, default="blue")
    parser.add_argument("--teleport-frame", type=int, default=32)
    parser.add_argument("--teleport-dy", type=float, default=96.0)
    parser.add_argument("--speed", type=float, default=56.0)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--decode-batch-size", type=int, default=64)
    return parser.parse_args()


def triangle_wave_position(frame_index: int, speed: float) -> float:
    low = RADIUS + 4.0
    high = IMAGE_SIZE - RADIUS - 4.0
    width = high - low
    start = 32.0
    phase = (start - low + speed * frame_index / FPS) % (2.0 * width)
    return low + (phase if phase <= width else 2.0 * width - phase)


def make_videos(
    color_name: str,
    teleport_frame: int,
    teleport_dy: float,
    speed: float,
) -> tuple[torch.Tensor, torch.Tensor, list[list[float]], list[list[float]]]:
    if not 1 <= teleport_frame < FRAMES:
        raise ValueError("teleport frame must be in [1, 63]")
    standard_y = 80.0
    teleported_y = standard_y + teleport_dy
    margin = RADIUS + 3.0
    if not margin <= teleported_y <= IMAGE_SIZE - margin:
        raise ValueError("teleported y position would put the circle outside the image")
    renderer = SubpixelCircleRenderer(radius=RADIUS)
    color_index = COLOR_NAMES.index(color_name)
    standard_frames: list[torch.Tensor] = []
    teleport_frames: list[torch.Tensor] = []
    standard_positions: list[list[float]] = []
    teleport_positions: list[list[float]] = []
    for frame_index in range(FRAMES):
        x = triangle_wave_position(frame_index, speed)
        smooth_position = [x, standard_y]
        teleport_position = [
            x,
            teleported_y if frame_index >= teleport_frame else standard_y,
        ]
        standard_positions.append(smooth_position)
        teleport_positions.append(teleport_position)
        standard_frames.append(renderer.render([tuple(smooth_position)], [color_index]))
        teleport_frames.append(renderer.render([tuple(teleport_position)], [color_index]))
    return (
        torch.stack(standard_frames),
        torch.stack(teleport_frames),
        standard_positions,
        teleport_positions,
    )


@torch.inference_mode()
def decode_codes(
    autoencoder: torch.nn.Module,
    codes: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    indices = torch.from_numpy(codes.astype(np.int64, copy=False))
    decoded: list[torch.Tensor] = []
    for start in range(0, indices.shape[0], batch_size):
        batch_indices = indices[start : start + batch_size].to(device)
        quantized = autoencoder.quantizer.indices_to_codes(batch_indices).permute(0, 3, 1, 2)
        decoded.append(torch.sigmoid(autoencoder.decode(quantized)).cpu())
    images = torch.cat(decoded).clamp(0.0, 1.0).mul(255).round().byte()
    return images.permute(0, 2, 3, 1).numpy()


def tensor_frames_to_arrays(frames: torch.Tensor) -> np.ndarray:
    return frames.permute(0, 2, 3, 1).numpy()


def write_video(arrays: np.ndarray, output_dir: Path, stem: str) -> Path:
    frames_dir = output_dir / f"{stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for frame_index, array in enumerate(arrays):
        Image.fromarray(array).save(
            frames_dir / f"frame_{frame_index:03d}.png", compress_level=1
        )
    video_path = output_dir / f"{stem}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-framerate",
            str(FPS),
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
    return video_path


def write_side_by_side(left: Path, right: Path, output_dir: Path) -> Path:
    output = output_dir / "smooth_vs_teleport_fsq_decoded.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(left),
            "-i",
            str(right),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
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
    model_path = args.model.expanduser().resolve()
    fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    smooth, teleport, smooth_positions, teleport_positions = make_videos(
        args.color, args.teleport_frame, args.teleport_dy, args.speed
    )
    if not torch.equal(smooth[: args.teleport_frame], teleport[: args.teleport_frame]):
        raise RuntimeError("videos differ before the teleport frame")
    original_smooth = write_video(tensor_frames_to_arrays(smooth), output_dir, "smooth_original")
    original_teleport = write_video(
        tensor_frames_to_arrays(teleport), output_dir, "teleport_original"
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading FSQ autoencoder on {device}", flush=True)
    autoencoder = load_autoencoder(fsq_checkpoint, device)
    frames = torch.cat([smooth, teleport])
    encoding_started = time.perf_counter()
    codes = encode_frames(autoencoder, frames, device, args.encode_batch_size)
    smooth_codes = codes[:FRAMES]
    teleport_codes = codes[FRAMES:]
    encoding_seconds = time.perf_counter() - encoding_started
    if not np.array_equal(
        smooth_codes[: args.teleport_frame], teleport_codes[: args.teleport_frame]
    ):
        raise RuntimeError("FSQ codes differ before the teleport frame")
    np.savez_compressed(
        output_dir / "paired_codes.npz",
        smooth=smooth_codes,
        teleport=teleport_codes,
    )

    decoded = decode_codes(
        autoencoder, np.concatenate([smooth_codes, teleport_codes]), device, args.decode_batch_size
    )
    decoded_smooth = write_video(decoded[:FRAMES], output_dir, "smooth_fsq_decoded")
    decoded_teleport = write_video(decoded[FRAMES:], output_dir, "teleport_fsq_decoded")
    side_by_side = write_side_by_side(decoded_smooth, decoded_teleport, output_dir)
    del autoencoder
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"Loading transformer from {model_path}", flush=True)
    transformer, _tokenizer, config = load(str(model_path), return_config=True, lazy=False)
    if int(config["vocab_size"]) != FSQ_CODEBOOK_SIZE + 4:
        raise ValueError(f"unexpected vocabulary size {config['vocab_size']}")
    documents = np.stack([make_document(smooth_codes), make_document(teleport_codes)])
    scoring_started = time.perf_counter()
    nll, targets = score_pair(transformer, documents)
    scoring_seconds = time.perf_counter() - scoring_started

    visual_mask = targets < FSQ_CODEBOOK_SIZE
    all_mean_nll = nll.mean(axis=1)
    visual_mean_nll = np.asarray(
        [nll[row][visual_mask[row]].mean() for row in range(2)]
    )
    frame_mean_nll = np.empty((2, FRAMES), dtype=np.float64)
    for frame_index in range(FRAMES):
        start = 1 + frame_index * 65
        stop = start + 64
        frame_mean_nll[:, frame_index] = nll[:, start:stop].mean(axis=1)
    frame_ppl = np.exp(frame_mean_nll)
    post_slice = slice(args.teleport_frame, FRAMES)
    pre_slice = slice(0, args.teleport_frame)
    post_mean_nll = frame_mean_nll[:, post_slice].mean(axis=1)
    pre_mean_nll = frame_mean_nll[:, pre_slice].mean(axis=1)

    result = {
        "event": "done",
        "model": str(model_path),
        "model_sha256": sha256(model_path / "model.safetensors"),
        "fsq_checkpoint": str(fsq_checkpoint),
        "fsq_checkpoint_sha256": sha256(fsq_checkpoint),
        "design": {
            "frames": FRAMES,
            "fps": FPS,
            "duration_seconds": FRAMES / FPS,
            "ball_count": 1,
            "color": args.color,
            "radius_pixels": RADIUS,
            "horizontal_speed_pixels_per_second": args.speed,
            "teleport_frame": args.teleport_frame,
            "teleport_time_seconds": args.teleport_frame / FPS,
            "teleport_delta_xy": [0.0, args.teleport_dy],
            "smooth_positions_xy": smooth_positions,
            "teleport_positions_xy": teleport_positions,
        },
        "perplexity": {
            "smooth": {
                "all_tokens": float(math.exp(all_mean_nll[0])),
                "visual_tokens": float(math.exp(visual_mean_nll[0])),
                "pre_teleport_visual_tokens": float(math.exp(pre_mean_nll[0])),
                "post_teleport_visual_tokens": float(math.exp(post_mean_nll[0])),
                "teleport_frame_visual_tokens": float(frame_ppl[0, args.teleport_frame]),
            },
            "teleport": {
                "all_tokens": float(math.exp(all_mean_nll[1])),
                "visual_tokens": float(math.exp(visual_mean_nll[1])),
                "pre_teleport_visual_tokens": float(math.exp(pre_mean_nll[1])),
                "post_teleport_visual_tokens": float(math.exp(post_mean_nll[1])),
                "teleport_frame_visual_tokens": float(frame_ppl[1, args.teleport_frame]),
            },
            "teleport_over_smooth_visual_ratio": float(
                math.exp(visual_mean_nll[1] - visual_mean_nll[0])
            ),
            "teleport_over_smooth_post_event_ratio": float(
                math.exp(post_mean_nll[1] - post_mean_nll[0])
            ),
            "teleport_over_smooth_event_frame_ratio": float(
                math.exp(
                    frame_mean_nll[1, args.teleport_frame]
                    - frame_mean_nll[0, args.teleport_frame]
                )
            ),
        },
        "per_frame": [
            {
                "frame": frame_index,
                "time_seconds": frame_index / FPS,
                "smooth_mean_nll": float(frame_mean_nll[0, frame_index]),
                "smooth_ppl": float(frame_ppl[0, frame_index]),
                "teleport_mean_nll": float(frame_mean_nll[1, frame_index]),
                "teleport_ppl": float(frame_ppl[1, frame_index]),
            }
            for frame_index in range(FRAMES)
        ],
        "encoding_seconds": encoding_seconds,
        "scoring_seconds": scoring_seconds,
        "artifacts": {
            "smooth_original": str(original_smooth),
            "teleport_original": str(original_teleport),
            "smooth_fsq_decoded": str(decoded_smooth),
            "teleport_fsq_decoded": str(decoded_teleport),
            "side_by_side_fsq_decoded": str(side_by_side),
            "paired_codes": str(output_dir / "paired_codes.npz"),
            "results": str(output_dir / "results.json"),
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    mx.clear_cache()


if __name__ == "__main__":
    main()
