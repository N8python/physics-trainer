#!/usr/bin/env python3
"""Render a diagram from an actual training frame and actual FSQ activations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spark-gpt"))

from physics_online import OnlinePhysicsVideoDataset, PhysicsVideoConfig  # noqa: E402
from tinyworld.fsq_autoencoder import (  # noqa: E402
    FSQAutoencoder,
    FSQAutoencoderConfig,
)


BG = "#F6F8FC"
NAVY = "#18212F"
TEXT = "#243247"
MUTED = "#64748B"
LINE = "#CBD5E1"
BLUE = "#2563EB"
CYAN = "#06B6D4"
GREEN = "#10B981"
ORANGE = "#F59E0B"
RED = "#EF4444"
PURPLE = "#8B5CF6"
DIM_COLORS = (RED, ORANGE, GREEN, CYAN, BLUE, PURPLE)
LEVELS = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT
        / "artifacts/physics_transformer_samples/step_0005000/fsq_best.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts/fsq_encoder_diagram",
    )
    parser.add_argument("--data-seed", type=int, default=20_260_718)
    parser.add_argument("--document-index", type=int, default=1)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--selected-row", type=int, default=6)
    parser.add_argument("--selected-column", type=int, default=4)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_autoencoder(path: Path) -> tuple[FSQAutoencoder, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload["model_config"]
    config = FSQAutoencoderConfig(
        image_size=int(saved["image_size"]),
        latent_size=int(saved["latent_size"]),
        base_channels=int(saved["base_channels"]),
        channel_multipliers=tuple(saved["channel_multipliers"]),
        num_res_blocks=int(saved["num_res_blocks"]),
        levels=tuple(saved["levels"]),
    )
    model = FSQAutoencoder(config).eval()
    model.load_state_dict(payload["model"], strict=True)
    return model, payload


def card(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    facecolor: str = "white",
    edgecolor: str = LINE,
    linewidth: float = 1.4,
    radius: float = 0.14,
    zorder: int = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    axis.add_patch(patch)
    return patch


def arrow(
    axis: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = BLUE,
    linewidth: float = 2.2,
) -> FancyArrowPatch:
    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=linewidth,
        color=color,
        zorder=5,
    )
    axis.add_patch(patch)
    return patch


def format_vector(values: np.ndarray, decimals: int) -> list[str]:
    strings = [f"{value:+.{decimals}f}" for value in values]
    return [", ".join(strings[:3]), ", ".join(strings[3:])]


def quantized_label(values: np.ndarray) -> str:
    labels = {
        -1.0: "−1",
        -0.5: "−½",
        0.0: "0",
        0.5: "½",
        1.0: "1",
    }
    return "[" + ", ".join(labels[float(value)] for value in values) + "]"


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.document_index < 0:
        raise ValueError("--document-index must be nonnegative")
    if not 0 <= args.frame_index < 64:
        raise ValueError("--frame-index must be in [0, 63]")
    if not 0 <= args.selected_row < 8 or not 0 <= args.selected_column < 8:
        raise ValueError("selected latent coordinates must be in [0, 7]")

    print("Generating an exact online-training-distribution frame...", flush=True)
    dataset = OnlinePhysicsVideoDataset(
        steps=1,
        documents_per_batch=args.document_index + 1,
        rank=0,
        world_size=1,
        seed=args.data_seed,
        config=PhysicsVideoConfig(),
    )
    video, empty_flag, ball_count = dataset[args.document_index]
    frame = video[args.frame_index]
    input_array = frame.permute(1, 2, 0).contiguous().numpy()
    Image.fromarray(input_array, mode="RGB").save(output_dir / "input_training_frame.png")

    print("Computing actual encoder and FSQ activations...", flush=True)
    model, checkpoint = load_autoencoder(checkpoint_path)
    inputs = frame.unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
    with torch.inference_mode():
        raw_tensor = model.encoder(inputs)
        bounded_tensor = model.quantizer.bound(raw_tensor)
        quantized_tensor, indices_tensor = model.quantizer(raw_tensor)

    raw = raw_tensor[0].numpy()
    # With five levels, the internal rounded domain is [-2, 2]. Dividing the
    # pre-round bounded value by two puts it on the same normalized [-1, 1]
    # scale as the final discrete values.
    bounded = (bounded_tensor[0] / 2.0).numpy()
    quantized = quantized_tensor[0].numpy()
    indices = indices_tensor[0].numpy()
    row = args.selected_row
    column = args.selected_column
    selected_raw = raw[:, row, column]
    selected_bounded = bounded[:, row, column]
    selected_quantized = quantized[:, row, column]
    selected_index = int(indices[row, column])

    np.savez_compressed(
        output_dir / "actual_latents.npz",
        input_rgb=input_array,
        raw_latent=raw,
        bounded_normalized_latent=bounded,
        quantized_latent=quantized,
        token_indices=indices,
        selected_row=np.asarray(row),
        selected_column=np.asarray(column),
    )

    metadata = {
        "uses_actual_training_frame": True,
        "uses_actual_checkpoint_activations": True,
        "data_seed": args.data_seed,
        "global_document_index": args.document_index,
        "video_frame_index": args.frame_index,
        "ball_count": int(ball_count),
        "empty": bool(empty_flag),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "model_config": model.config_dict(),
        "selected_cell": {
            "row": row,
            "column": column,
            "raw_encoder_values": selected_raw.tolist(),
            "bounded_normalized_values": selected_bounded.tolist(),
            "quantized_values": selected_quantized.tolist(),
            "token_id": selected_index,
        },
        "arrays": str((output_dir / "actual_latents.npz").resolve()),
    }
    (output_dir / "diagram_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print("Rendering centered diagram...", flush=True)
    figure = plt.figure(figsize=(16, 9), dpi=200, facecolor=BG)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 9)
    axis.axis("off")

    axis.text(
        0.55,
        8.62,
        "How the 8×8 FSQ image encoder works",
        fontsize=25,
        fontweight="bold",
        color=NAVY,
        va="center",
    )
    axis.text(
        0.57,
        8.23,
        "A convolutional encoder produces 64 spatial cells. Each cell contains six scalars, and FSQ snaps each scalar to one of five fixed levels.",
        fontsize=12.4,
        color=MUTED,
        va="center",
    )
    badge = FancyBboxPatch(
        (12.95, 8.34),
        2.5,
        0.42,
        boxstyle="round,pad=0.02,rounding_size=0.17",
        facecolor="#E8F7EF",
        edgecolor="#A7D9BA",
        linewidth=1.0,
    )
    axis.add_patch(badge)
    axis.text(
        14.2,
        8.55,
        "ACTUAL MODEL ACTIVATIONS",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#147A44",
    )

    # 1. Exact input frame.
    input_x, input_y, input_w, input_h = 0.35, 4.15, 3.0, 3.55
    card(axis, input_x, input_y, input_w, input_h)
    axis.text(
        input_x + input_w / 2,
        7.42,
        "1 · Input image",
        ha="center",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
    )
    axis.imshow(input_array, extent=(0.66, 3.04, 4.68, 7.06), zorder=2)
    axis.add_patch(
        Rectangle(
            (0.66, 4.68),
            2.38,
            2.38,
            fill=False,
            edgecolor=LINE,
            linewidth=1.2,
            zorder=3,
        )
    )
    axis.text(
        input_x + input_w / 2,
        4.43,
        f"actual training frame · {int(ball_count)} balls",
        ha="center",
        va="center",
        fontsize=10.4,
        color=TEXT,
        fontweight="bold",
    )

    # 2. Encoder tower.
    encoder_x, encoder_y, encoder_w, encoder_h = 3.85, 4.15, 3.1, 3.55
    card(axis, encoder_x, encoder_y, encoder_w, encoder_h)
    axis.text(
        encoder_x + encoder_w / 2,
        7.42,
        "2 · Convolutional encoder",
        ha="center",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
    )
    stages = (
        ("256² × 32", 2.08, "#DBEAFE"),
        ("128² × 32", 1.89, "#D6EEFE"),
        ("64² × 64", 1.68, "#CFFAFE"),
        ("32² × 64", 1.47, "#CCFBF1"),
        ("16² × 128", 1.27, "#D1FAE5"),
        ("8² × 128", 1.07, "#DCFCE7"),
    )
    encoder_center = encoder_x + encoder_w / 2
    start_y = 6.91
    for stage_index, (label, width, color) in enumerate(stages):
        y = start_y - stage_index * 0.37
        axis.add_patch(
            FancyBboxPatch(
                (encoder_center - width / 2, y - 0.25),
                width,
                0.28,
                boxstyle="round,pad=0.01,rounding_size=0.04",
                facecolor=color,
                edgecolor="#7FA5C6",
                linewidth=0.9,
                zorder=3,
            )
        )
        axis.text(
            encoder_center,
            y - 0.11,
            label,
            ha="center",
            va="center",
            fontsize=8.4,
            color=TEXT,
            zorder=4,
        )
        if stage_index < len(stages) - 1:
            axis.add_patch(
                FancyArrowPatch(
                    (encoder_center, y - 0.26),
                    (encoder_center, y - 0.36),
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=0.8,
                    color=MUTED,
                    zorder=4,
                )
            )
    axis.text(
        encoder_center,
        4.47,
        "2 ResBlocks per stage  ·  5× average pooling",
        ha="center",
        va="center",
        fontsize=9.1,
        color=MUTED,
    )

    # 3. Actual continuous bounded latent tensor.
    latent_x, latent_y, latent_w, latent_h = 7.4, 4.15, 3.4, 3.55
    card(axis, latent_x, latent_y, latent_w, latent_h)
    axis.text(
        latent_x + latent_w / 2,
        7.42,
        "3 · Continuous latent tensor",
        ha="center",
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
    )
    grid_x, grid_y, grid_size = 7.82, 4.73, 2.56
    cell_size = grid_size / 8
    for grid_row in range(8):
        for grid_column in range(8):
            x = grid_x + grid_column * cell_size
            y = grid_y + (7 - grid_row) * cell_size
            axis.add_patch(
                Rectangle(
                    (x, y),
                    cell_size,
                    cell_size,
                    facecolor="#F8FAFC",
                    edgecolor=LINE,
                    linewidth=0.55,
                    zorder=2,
                )
            )
            for dimension, color in enumerate(DIM_COLORS):
                bar_width = cell_size * 0.075
                bar_x = x + cell_size * 0.16 + dimension * cell_size * 0.115
                normalized = (float(bounded[dimension, grid_row, grid_column]) + 1.0) / 2.0
                bar_height = cell_size * (0.18 + 0.62 * normalized)
                axis.add_patch(
                    Rectangle(
                        (bar_x, y + cell_size * 0.10),
                        bar_width,
                        bar_height,
                        facecolor=color,
                        edgecolor="none",
                        alpha=0.9,
                        zorder=3,
                    )
                )
    selected_x = grid_x + column * cell_size
    selected_y = grid_y + (7 - row) * cell_size
    axis.add_patch(
        Rectangle(
            (selected_x, selected_y),
            cell_size,
            cell_size,
            fill=False,
            edgecolor=ORANGE,
            linewidth=3.0,
            zorder=6,
        )
    )
    axis.text(
        latent_x + latent_w / 2,
        4.43,
        "actual tensor shape: 8 × 8 × 6",
        ha="center",
        va="center",
        fontsize=10.4,
        fontweight="bold",
        color=TEXT,
    )

    # 4. Actual token IDs.
    output_x, output_y, output_w, output_h = 11.75, 4.15, 3.9, 3.55
    card(axis, output_x, output_y, output_w, output_h)
    axis.text(
        output_x + output_w / 2,
        7.42,
        "4 · Discrete 8×8 token grid",
        ha="center",
        fontsize=12.6,
        fontweight="bold",
        color=NAVY,
    )
    output_grid_x, output_grid_y, output_grid_size = 12.42, 4.73, 2.56
    colormap = plt.get_cmap("viridis")
    for grid_row in range(8):
        for grid_column in range(8):
            x = output_grid_x + grid_column * cell_size
            y = output_grid_y + (7 - grid_row) * cell_size
            color = colormap(float(indices[grid_row, grid_column]) / 15624.0)
            axis.add_patch(
                Rectangle(
                    (x, y),
                    cell_size,
                    cell_size,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=2,
                )
            )
    output_selected_x = output_grid_x + column * cell_size
    output_selected_y = output_grid_y + (7 - row) * cell_size
    axis.add_patch(
        Rectangle(
            (output_selected_x, output_selected_y),
            cell_size,
            cell_size,
            fill=False,
            edgecolor=ORANGE,
            linewidth=3.0,
            zorder=6,
        )
    )
    axis.text(
        output_selected_x + cell_size / 2,
        output_selected_y + cell_size / 2,
        str(selected_index),
        ha="center",
        va="center",
        fontsize=5.5,
        fontweight="bold",
        color="white",
        zorder=7,
    )
    axis.text(
        output_x + output_w / 2,
        4.43,
        "64 actual token IDs · each in [0, 15,624]",
        ha="center",
        va="center",
        fontsize=10.1,
        fontweight="bold",
        color=TEXT,
    )

    arrow(axis, input_x + input_w + 0.02, 5.93, encoder_x - 0.04, 5.93)
    arrow(axis, encoder_x + encoder_w + 0.02, 5.93, latent_x - 0.04, 5.93)
    arrow(
        axis,
        latent_x + latent_w + 0.02,
        5.93,
        output_x - 0.04,
        5.93,
        color=ORANGE,
    )
    axis.text(
        11.28,
        6.20,
        "FSQ",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=ORANGE,
    )
    axis.text(
        11.28,
        5.68,
        "independent\nscalar quantization",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )

    # Route the zoom connector around the shape label instead of through it.
    route_x = latent_x + latent_w - 0.10
    axis.plot(
        [selected_x + cell_size, route_x, route_x, 7.05],
        [
            selected_y + cell_size / 2,
            selected_y + cell_size / 2,
            3.70,
            3.55,
        ],
        color=ORANGE,
        linewidth=1.7,
        linestyle=(0, (4, 3)),
        zorder=2,
    )

    # Actual selected-cell values.
    card(axis, 0.35, 0.38, 15.3, 3.17, edgecolor="#F0B44D", linewidth=1.8)
    axis.text(
        0.72,
        3.27,
        "Zoom into one actual spatial cell",
        fontsize=14.2,
        fontweight="bold",
        color=NAVY,
    )
    axis.text(
        0.72,
        3.00,
        f"Selected cell: row {row}, column {column}.",
        fontsize=10.3,
        color=MUTED,
    )
    axis.text(
        7.35,
        3.00,
        "Six actual bounded values independently snap to their nearest FSQ levels",
        ha="center",
        fontsize=10.1,
        fontweight="bold",
        color=TEXT,
    )

    card(
        axis,
        0.78,
        1.02,
        2.52,
        1.58,
        facecolor="#F8FAFC",
        linewidth=1.0,
        radius=0.10,
    )
    axis.text(
        2.04,
        2.34,
        "Actual encoder cell",
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color=TEXT,
    )
    axis.text(
        2.04,
        2.02,
        "raw z(r,c) ∈ ℝ⁶",
        ha="center",
        fontsize=13.2,
        fontweight="bold",
        color=BLUE,
    )
    raw_lines = format_vector(selected_raw, 3)
    axis.text(2.04, 1.68, raw_lines[0], ha="center", fontsize=8.2, color=TEXT)
    axis.text(2.04, 1.46, raw_lines[1], ha="center", fontsize=8.2, color=TEXT)
    axis.text(2.04, 1.18, "tanh bound", ha="center", fontsize=9.2, color=MUTED)
    arrow(axis, 3.36, 1.82, 3.76, 1.82, linewidth=1.8)

    line_x0, line_x1 = 4.48, 9.24
    line_ys = np.linspace(2.58, 0.78, 6)
    for dimension, (value, quantized_value, y, color) in enumerate(
        zip(selected_bounded, selected_quantized, line_ys, DIM_COLORS), start=1
    ):
        axis.text(
            3.82,
            y,
            f"dim {dimension}",
            ha="left",
            va="center",
            fontsize=8.7,
            color=color,
            fontweight="bold",
        )
        axis.plot([line_x0, line_x1], [y, y], color=LINE, linewidth=1.5, zorder=2)
        for level in LEVELS:
            x = line_x0 + (level + 1.0) / 2.0 * (line_x1 - line_x0)
            selected = np.isclose(level, quantized_value)
            axis.scatter(
                [x],
                [y],
                s=64 if selected else 26,
                color=color if selected else "white",
                edgecolor=color if selected else MUTED,
                linewidth=1.2,
                zorder=4,
            )
            if dimension == 6:
                axis.text(
                    x,
                    y - 0.22,
                    f"{level:g}",
                    ha="center",
                    va="top",
                    fontsize=7.7,
                    color=MUTED,
                )
        value_x = line_x0 + (float(value) + 1.0) / 2.0 * (line_x1 - line_x0)
        target_x = line_x0 + (float(quantized_value) + 1.0) / 2.0 * (
            line_x1 - line_x0
        )
        axis.scatter(
            [value_x], [y + 0.105], marker="v", s=34, color=NAVY, zorder=6
        )
        axis.add_patch(
            FancyArrowPatch(
                (value_x, y + 0.07),
                (target_x, y + 0.025),
                arrowstyle="->",
                mutation_scale=8,
                linewidth=0.9,
                color=color,
                alpha=0.9,
                zorder=5,
            )
        )
        axis.text(
            9.50,
            y,
            f"{value:+.3f} → {quantized_value:+.1f}",
            ha="left",
            va="center",
            fontsize=8.4,
            color=TEXT,
        )

    card(
        axis,
        11.45,
        0.75,
        3.72,
        2.17,
        facecolor="#FFF8E8",
        edgecolor="#F0B44D",
        linewidth=1.2,
        radius=0.12,
    )
    axis.text(
        13.31,
        2.63,
        "Actual quantized cell",
        ha="center",
        fontsize=11.3,
        fontweight="bold",
        color=TEXT,
    )
    axis.text(13.31, 2.30, "q(r,c) =", ha="center", fontsize=10.3, color=MUTED)
    axis.text(
        13.31,
        1.95,
        quantized_label(selected_quantized),
        ha="center",
        fontsize=13.2,
        fontweight="bold",
        color=ORANGE,
    )
    axis.text(13.31, 1.51, "six base-5 digits", ha="center", fontsize=9.8, color=TEXT)
    axis.text(
        13.31,
        1.20,
        "5⁶ = 15,625 possible cell states",
        ha="center",
        fontsize=9.8,
        color=TEXT,
    )
    axis.text(
        13.31,
        0.91,
        f"→ actual token ID {selected_index}",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=BLUE,
    )
    arrow(axis, 10.62, 1.82, 11.38, 1.82, color=ORANGE, linewidth=1.8)

    axis.text(
        15.55,
        0.13,
        "No learned codebook · no nearest-neighbor embedding lookup · straight-through rounding during training",
        ha="right",
        va="bottom",
        fontsize=9.2,
        color=MUTED,
    )

    png_path = output_dir / "fsq_encoder_8x8x6_diagram.png"
    pdf_path = output_dir / "fsq_encoder_8x8x6_diagram.pdf"
    figure.savefig(png_path, dpi=200, facecolor=BG)
    figure.savefig(pdf_path, facecolor=BG)
    plt.close(figure)
    print(json.dumps({"event": "done", **metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
