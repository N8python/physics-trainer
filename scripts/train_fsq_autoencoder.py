#!/usr/bin/env python3
"""Train an FSQ autoencoder on the toy-shapes dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig
from tinyworld.online_circles import OnlineCircleDataset, dataset_description as circle_dataset_description


@dataclass
class TrainConfig:
    data_root: str
    data_mode: str
    train_examples_per_epoch: int
    val_examples: int
    circle_radius: int
    circle_supersample: int
    physics_duration_seconds: float
    physics_hz: int
    initial_checkpoint: str | None
    run_dir: str
    epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    weight_decay: float
    foreground_weight: float
    latent_size: int
    base_channels: int
    num_res_blocks: int
    seed: int
    precision: str
    log_every: int
    max_steps: int | None
    max_val_batches: int | None


class ImageListDataset(Dataset[Tensor]):
    def __init__(self, data_root: Path, split_file: Path) -> None:
        self.data_root = data_root
        self.paths = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        if not self.paths:
            raise ValueError(f"empty split file: {split_file}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tensor:
        with Image.open(self.data_root / self.paths[index]) as image:
            array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/toy_shapes_100k"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/fsq_4x4x6"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--foreground-weight", type=float, default=4.0)
    parser.add_argument("--latent-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--num-res-blocks", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20_260_717)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument(
        "--online-fixed-circles",
        action="store_true",
        help="Generate fixed-radius circle images in workers instead of reading image files.",
    )
    parser.add_argument(
        "--online-physics-circles",
        action="store_true",
        help="Generate an 80% physics-frame / 20% original static circle mixture.",
    )
    parser.add_argument("--train-examples-per-epoch", type=int, default=90_000)
    parser.add_argument("--val-examples", type=int, default=10_000)
    parser.add_argument("--circle-radius", type=int, default=16)
    parser.add_argument("--circle-supersample", type=int, default=4)
    parser.add_argument("--physics-duration-seconds", type=float, default=8.0)
    parser.add_argument("--physics-hz", type=int, default=120)
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        help="Initialize model weights from this checkpoint while starting a fresh optimizer.",
    )
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(
    dataset: Dataset[Tensor],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=num_workers > 0,
        prefetch_factor=3 if num_workers > 0 else None,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def learning_rate_at_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def reconstruction_loss(logits: Tensor, target: Tensor, foreground_weight: float) -> tuple[Tensor, dict[str, Tensor]]:
    foreground = (target < 0.99).any(dim=1, keepdim=True)
    pixel_weights = 1.0 + foreground_weight * foreground.to(dtype=target.dtype)
    per_channel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = (per_channel_bce * pixel_weights).sum() / (pixel_weights.sum() * target.shape[1])
    reconstruction = torch.sigmoid(logits)
    absolute = (reconstruction - target).abs()
    squared = (reconstruction - target).square()
    return loss, {
        "l1": absolute.mean(),
        "mse": squared.mean(),
        "foreground_l1": (absolute * foreground).sum() / (foreground.sum() * target.shape[1]).clamp_min(1),
        "background_l1": (absolute * ~foreground).sum() / ((~foreground).sum() * target.shape[1]).clamp_min(1),
    }


def autocast_context(precision: str):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def batch_to_device(batch: Tensor, device: torch.device) -> Tensor:
    target = batch.to(device=device, non_blocking=True, memory_format=torch.channels_last)
    if target.dtype == torch.uint8:
        target = target.to(dtype=torch.float32).div_(255.0)
    return target


@torch.inference_mode()
def evaluate(
    model: FSQAutoencoder,
    loader: DataLoader[Tensor],
    device: torch.device,
    precision: str,
    foreground_weight: float,
    max_batches: int | None,
) -> tuple[dict[str, Any], Tensor, Tensor]:
    model.eval()
    totals = {key: 0.0 for key in ("loss", "l1", "mse", "foreground_l1", "background_l1")}
    examples = 0
    code_counts = torch.zeros(model.codebook_size, dtype=torch.long)
    level_counts = torch.zeros((len(model.config.levels), max(model.config.levels)), dtype=torch.long)
    preview_target: Tensor | None = None
    preview_reconstruction: Tensor | None = None

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        target = batch_to_device(batch, device)
        with autocast_context(precision):
            logits, indices, raw = model(target)
            loss, metrics = reconstruction_loss(logits, target, foreground_weight)
        reconstruction = torch.sigmoid(logits.float())
        batch_size = target.shape[0]
        examples += batch_size
        totals["loss"] += float(loss) * batch_size
        for key, value in metrics.items():
            totals[key] += float(value) * batch_size
        code_counts += torch.bincount(indices.flatten().cpu(), minlength=model.codebook_size)
        quantized, _ = model.quantizer(raw)
        digits = (quantized.float() * 2.0 + 2.0).round().long().clamp_(0, 4)
        for dimension in range(digits.shape[1]):
            level_counts[dimension] += torch.bincount(digits[:, dimension].flatten().cpu(), minlength=5)
        if preview_target is None:
            preview_target = target[:8].float().cpu()
            preview_reconstruction = reconstruction[:8].cpu()

    if examples == 0 or preview_target is None or preview_reconstruction is None:
        raise RuntimeError("validation loader produced no examples")
    probabilities = code_counts.double() / code_counts.sum().clamp_min(1)
    nonzero = probabilities > 0
    perplexity = torch.exp(-(probabilities[nonzero] * probabilities[nonzero].log()).sum()).item()
    averaged = {key: value / examples for key, value in totals.items()}
    averaged.update(
        {
            "examples": examples,
            "psnr_db": -10.0 * math.log10(max(averaged["mse"], 1e-12)),
            "codes_used": int((code_counts > 0).sum()),
            "codebook_size": model.codebook_size,
            "codebook_usage": float((code_counts > 0).sum()) / model.codebook_size,
            "code_perplexity": perplexity,
            "level_counts": level_counts.tolist(),
        }
    )
    return averaged, preview_target, preview_reconstruction


def save_preview(path: Path, target: Tensor, reconstruction: Tensor, epoch: int, metrics: dict[str, Any]) -> None:
    count = min(8, target.shape[0])
    image_size = target.shape[-1]
    label_height = 28
    canvas = Image.new("RGB", (count * image_size, label_height + 2 * image_size), (210, 210, 210))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        f"epoch {epoch} | top: target | bottom: reconstruction | PSNR {metrics['psnr_db']:.2f} dB",
        fill=(0, 0, 0),
    )
    for column in range(count):
        for row, tensor in enumerate((target[column], reconstruction[column])):
            array = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array, mode="RGB"), (column * image_size, label_height + row * image_size))
    temporary = path.with_suffix(".png.tmp")
    canvas.save(temporary, format="PNG", compress_level=1)
    os.replace(temporary, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    data_root = args.data_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    previews_dir = run_dir / "previews"
    previews_dir.mkdir(exist_ok=True)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    if args.online_fixed_circles and args.online_physics_circles:
        raise ValueError("choose only one online dataset mode")
    if args.online_physics_circles:
        from tinyworld.online_physics_circles import (
            PhysicsMixedCircleDataset,
            dataset_description as physics_dataset_description,
        )

        train_dataset = PhysicsMixedCircleDataset(
            length=args.train_examples_per_epoch,
            radius=args.circle_radius,
            seed=args.seed,
            stochastic=True,
            duration_seconds=args.physics_duration_seconds,
            physics_hz=args.physics_hz,
        )
        val_dataset = PhysicsMixedCircleDataset(
            length=args.val_examples,
            radius=args.circle_radius,
            seed=args.seed + 1,
            stochastic=False,
            duration_seconds=args.physics_duration_seconds,
            physics_hz=args.physics_hz,
        )
        data_mode = "on_the_fly_physics_mix_fixed_radius_circles"
        dataset_metadata = physics_dataset_description(
            len(train_dataset),
            len(val_dataset),
            args.circle_radius,
            args.physics_duration_seconds,
            args.physics_hz,
        )
    elif args.online_fixed_circles:
        train_dataset = OnlineCircleDataset(
            length=args.train_examples_per_epoch,
            radius=args.circle_radius,
            seed=args.seed,
            stochastic=True,
            supersample=args.circle_supersample,
        )
        val_dataset = OnlineCircleDataset(
            length=args.val_examples,
            radius=args.circle_radius,
            seed=args.seed + 1,
            stochastic=False,
            supersample=args.circle_supersample,
        )
        data_mode = "on_the_fly_fixed_radius_circles"
        dataset_metadata = circle_dataset_description(
            len(train_dataset),
            len(val_dataset),
            args.circle_radius,
            args.circle_supersample,
        )
    else:
        train_dataset = ImageListDataset(data_root, data_root / "splits" / "train.txt")
        val_dataset = ImageListDataset(data_root, data_root / "splits" / "val.txt")
        data_mode = "image_files"
        dataset_metadata = {"mode": "image_files", "data_root": str(data_root)}
    train_loader = make_loader(train_dataset, args.batch_size, args.num_workers, True, args.seed)
    val_loader = make_loader(val_dataset, args.batch_size, args.num_workers, False, args.seed + 1)

    model_config = FSQAutoencoderConfig(
        latent_size=args.latent_size,
        base_channels=args.base_channels,
        num_res_blocks=args.num_res_blocks,
    )
    model = FSQAutoencoder(model_config).to(device="cuda", memory_format=torch.channels_last)
    initial_checkpoint_path = (
        args.initial_checkpoint.expanduser().resolve() if args.initial_checkpoint is not None else None
    )
    initial_checkpoint_info: dict[str, Any] | None = None
    if initial_checkpoint_path is not None:
        initial_checkpoint = torch.load(initial_checkpoint_path, map_location="cpu", weights_only=False)
        initial_model_config = initial_checkpoint["model_config"]
        expected_shape = model.config_dict()["latent_shape"]
        if list(initial_model_config["latent_shape"]) != expected_shape:
            raise ValueError(
                f"initial checkpoint latent shape {initial_model_config['latent_shape']} != {expected_shape}"
            )
        model.load_state_dict(initial_checkpoint["model"], strict=True)
        initial_checkpoint_info = {
            "path": str(initial_checkpoint_path),
            "source_epoch": int(initial_checkpoint["epoch"]) + 1,
            "source_global_step": int(initial_checkpoint["global_step"]),
            "source_validation": initial_checkpoint.get("validation"),
        }
        print(json.dumps({"event": "initialized", **initial_checkpoint_info}), flush=True)
    device = torch.device("cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    total_steps = args.epochs * len(train_loader)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config = TrainConfig(
        data_root=str(data_root),
        data_mode=data_mode,
        train_examples_per_epoch=len(train_dataset),
        val_examples=len(val_dataset),
        circle_radius=args.circle_radius,
        circle_supersample=args.circle_supersample,
        physics_duration_seconds=args.physics_duration_seconds,
        physics_hz=args.physics_hz,
        initial_checkpoint=(str(initial_checkpoint_path) if initial_checkpoint_path is not None else None),
        run_dir=str(run_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        foreground_weight=args.foreground_weight,
        latent_size=args.latent_size,
        base_channels=args.base_channels,
        num_res_blocks=args.num_res_blocks,
        seed=args.seed,
        precision=args.precision,
        log_every=args.log_every,
        max_steps=args.max_steps,
        max_val_batches=args.max_val_batches,
    )
    full_config = {
        "training": asdict(config),
        "model": model.config_dict(),
        "parameter_count": parameter_count,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "dataset": dataset_metadata,
        "initialization": initial_checkpoint_info,
    }
    config_path = run_dir / "config.json"
    if not config_path.exists():
        config_path.write_text(json.dumps(full_config, indent=2) + "\n", encoding="utf-8")

    checkpoint_path = checkpoints_dir / "latest.pt"
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if checkpoint_path.exists() and not args.no_resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_val_loss = float(checkpoint["best_val_loss"])
        print(f"Resuming at epoch={start_epoch} global_step={global_step}", flush=True)

    print(
        json.dumps(
            {
                "event": "start",
                "parameters": parameter_count,
                "latent_shape": model.config_dict()["latent_shape"],
                "codebook_size": model.codebook_size,
                "train_examples": len(train_dataset),
                "val_examples": len(val_dataset),
                "batches_per_epoch": len(train_loader),
                "total_steps": total_steps,
                "precision": args.precision,
                "device": torch.cuda.get_device_name(0),
                "data_mode": data_mode,
                "initial_checkpoint": initial_checkpoint_info,
            }
        ),
        flush=True,
    )

    stop_requested = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_started = time.monotonic()
        interval_started = epoch_started
        interval_examples = 0
        running_loss = 0.0
        running_steps = 0

        for batch_index, batch in enumerate(train_loader):
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_requested = True
                break
            target = batch_to_device(batch, device)
            learning_rate = learning_rate_at_step(
                global_step,
                total_steps,
                args.warmup_steps,
                args.learning_rate,
                args.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args.precision):
                logits, _indices, _raw = model(target)
                loss, _metrics = reconstruction_loss(logits, target, args.foreground_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            interval_examples += target.shape[0]
            running_loss += float(loss.detach())
            running_steps += 1
            if global_step % args.log_every == 0:
                now = time.monotonic()
                rate = interval_examples / max(now - interval_started, 1e-9)
                log_record = {
                    "event": "train",
                    "epoch": epoch + 1,
                    "batch": batch_index + 1,
                    "global_step": global_step,
                    "loss": running_loss / max(running_steps, 1),
                    "learning_rate": learning_rate,
                    "images_per_second": rate,
                    "gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                print(json.dumps(log_record), flush=True)
                append_jsonl(run_dir / "metrics.jsonl", log_record)
                interval_started = now
                interval_examples = 0
                running_loss = 0.0
                running_steps = 0

        metrics, preview_target, preview_reconstruction = evaluate(
            model,
            val_loader,
            device,
            args.precision,
            args.foreground_weight,
            args.max_val_batches,
        )
        epoch_seconds = time.monotonic() - epoch_started
        validation_record = {
            "event": "validation",
            "epoch": epoch + 1,
            "global_step": global_step,
            "epoch_seconds": epoch_seconds,
            **metrics,
        }
        print(json.dumps(validation_record), flush=True)
        append_jsonl(run_dir / "metrics.jsonl", validation_record)
        (run_dir / "validation_latest.json").write_text(
            json.dumps(validation_record, indent=2) + "\n", encoding="utf-8"
        )
        preview_path = previews_dir / f"epoch_{epoch + 1:03d}.png"
        save_preview(preview_path, preview_target, preview_reconstruction, epoch + 1, metrics)

        is_best = metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = metrics["loss"]
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "model_config": model.config_dict(),
            "train_config": asdict(config),
            "validation": validation_record,
        }
        atomic_torch_save(payload, checkpoint_path)
        if is_best:
            atomic_torch_save(payload, checkpoints_dir / "best.pt")
        if stop_requested:
            break

    print(
        json.dumps(
            {
                "event": "done",
                "epochs_completed": epoch + 1 if "epoch" in locals() else start_epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
