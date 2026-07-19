#!/usr/bin/env python3
"""Benchmark the on-the-fly fixed-radius circle input pipeline."""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyworld.online_circles import OnlineCircleDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--radius", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20_260_717)
    return parser.parse_args()


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.batches < 1:
        raise ValueError("workers, batch-size, and batches must be positive")
    length = (args.warmup_batches + args.batches + 1) * args.batch_size
    dataset = OnlineCircleDataset(
        length=length,
        radius=args.radius,
        seed=args.seed,
        stochastic=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=3,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )
    iterator = iter(loader)
    print(
        json.dumps(
            {
                "event": "warmup",
                "workers": args.workers,
                "batch_size": args.batch_size,
                "batches": args.warmup_batches,
            }
        ),
        flush=True,
    )
    for _ in range(args.warmup_batches):
        next(iterator)

    started = time.monotonic()
    examples = 0
    for batch_index in range(args.batches):
        batch = next(iterator)
        if batch.dtype != torch.uint8 or tuple(batch.shape[1:]) != (3, 256, 256):
            raise RuntimeError(f"unexpected generated batch: {batch.dtype} {tuple(batch.shape)}")
        examples += batch.shape[0]
        if (batch_index + 1) % 10 == 0 or batch_index + 1 == args.batches:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "batches": batch_index + 1,
                        "examples": examples,
                        "images_per_second": examples / elapsed,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
