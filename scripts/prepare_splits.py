#!/usr/bin/env python3
"""Create deterministic, shape-count-stratified 90k/10k train/val splits."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/toy_shapes_100k"))
    parser.add_argument("--seed", type=int, default=20_260_717)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    return parser.parse_args()


def atomic_write_lines(path: Path, lines: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.writelines(f"{line}\n" for line in lines)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    root = args.data_root.expanduser().resolve()
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val-fraction must be between 0 and 1")

    grouped: dict[int, list[str]] = defaultdict(list)
    with (root / "manifest.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            grouped[int(record["num_shapes"])].append(record["file"])

    train: list[str] = []
    val: list[str] = []
    train_counts: Counter[int] = Counter()
    val_counts: Counter[int] = Counter()
    for num_shapes, paths in sorted(grouped.items()):
        random.Random(args.seed + num_shapes * 1_000_003).shuffle(paths)
        val_size = round(len(paths) * args.val_fraction)
        val.extend(paths[:val_size])
        train.extend(paths[val_size:])
        val_counts[num_shapes] = val_size
        train_counts[num_shapes] = len(paths) - val_size

    random.Random(args.seed + 17).shuffle(train)
    random.Random(args.seed + 29).shuffle(val)
    if len(train) != 90_000 or len(val) != 10_000:
        raise RuntimeError(f"expected 90k/10k split, got {len(train)}/{len(val)}")
    if set(train) & set(val):
        raise RuntimeError("train and validation splits overlap")
    missing = [path for path in train + val if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} split images are missing; first: {missing[0]}")

    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_lines(split_dir / "train.txt", train)
    atomic_write_lines(split_dir / "val.txt", val)
    metadata = {
        "seed": args.seed,
        "stratified_by": "num_shapes",
        "train_size": len(train),
        "val_size": len(val),
        "train_count_distribution": dict(sorted(train_counts.items())),
        "val_count_distribution": dict(sorted(val_counts.items())),
    }
    temporary_metadata = split_dir / "split.json.tmp"
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_metadata, split_dir / "split.json")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
