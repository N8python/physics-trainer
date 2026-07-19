#!/usr/bin/env python3
"""Benchmark the 80/20 on-the-fly physics specialization input pipeline."""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyworld.online_physics_circles import PhysicsMixedCircleDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20_260_717)
    return parser.parse_args()


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    requested_length = (args.warmup_batches + args.batches + 1) * args.batch_size
    length = requested_length + (-requested_length % PhysicsMixedCircleDataset.group_size)
    dataset = PhysicsMixedCircleDataset(length=length, seed=args.seed, stochastic=True)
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
    print(json.dumps({"event": "warmup", "batches": args.warmup_batches}), flush=True)
    for _ in range(args.warmup_batches):
        next(iterator)
    started = time.monotonic()
    examples = 0
    for batch_index in range(args.batches):
        batch = next(iterator)
        examples += batch.shape[0]
        if (batch_index + 1) % 5 == 0 or batch_index + 1 == args.batches:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "batches": batch_index + 1,
                        "images_per_second": examples / elapsed,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
