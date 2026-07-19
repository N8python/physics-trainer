#!/usr/bin/env python3
"""Export the physics transformer and FSQ decoder for the static WebGPU demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors import safe_open


GROUP_SIZE = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-model", type=Path, required=True)
    parser.add_argument("--fsq-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument(
        "--transformer-only",
        action="store_true",
        help="Replace only the transformer entry while preserving codec/decoder assets.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f32_to_bf16_bits(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint32) & 0xFFFF


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def quantize_matrix(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, columns = values.shape
    if columns % GROUP_SIZE:
        raise ValueError(f"matrix width {columns} is not divisible by {GROUP_SIZE}")
    groups = columns // GROUP_SIZE
    grouped = values.reshape(rows, groups, GROUP_SIZE)
    minimum = grouped.min(axis=-1)
    maximum = grouped.max(axis=-1)
    scale = (maximum - minimum) / 254.0
    scale[scale == 0.0] = 1e-8
    bias = (maximum + minimum) / 2.0
    scale_bits = f32_to_bf16_bits(scale)
    bias_bits = f32_to_bf16_bits(bias)
    decoded_scale = bf16_bits_to_f32(scale_bits)
    decoded_bias = bf16_bits_to_f32(bias_bits)
    quantized = np.floor(
        (grouped - decoded_bias[..., None]) / decoded_scale[..., None] + 0.5
    )
    quantized = np.clip(quantized, -127, 127).astype(np.int8)
    metadata = ((scale_bits << 16) | bias_bits).astype("<u4")
    return quantized, metadata


def export_transformer(hf_dir: Path, destination: Path, step: int) -> dict[str, object]:
    config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    source = hf_dir / "model.safetensors"
    payload = bytearray()
    tensors: dict[str, object] = {}
    quantized_count = 0
    float_count = 0
    with safe_open(source, framework="numpy") as handle:
        names = sorted(handle.keys())
        for tensor_index, name in enumerate(names, start=1):
            values = np.asarray(handle.get_tensor(name), dtype=np.float32)
            shape = list(values.shape)
            if values.ndim == 2 and values.shape[1] % GROUP_SIZE == 0:
                quantized, metadata = quantize_matrix(values)
                weight_offset = len(payload)
                weight_bytes = quantized.tobytes(order="C")
                payload.extend(weight_bytes)
                metadata_offset = len(payload)
                metadata_bytes = metadata.tobytes(order="C")
                payload.extend(metadata_bytes)
                tensors[name] = {
                    "kind": "q8",
                    "shape": shape,
                    "group_size": GROUP_SIZE,
                    "groups": values.shape[1] // GROUP_SIZE,
                    "weights": [weight_offset, len(weight_bytes)],
                    "metadata": [metadata_offset, len(metadata_bytes)],
                }
                quantized_count += 1
            else:
                offset = len(payload)
                raw = values.astype("<f4", copy=False).tobytes(order="C")
                payload.extend(raw)
                tensors[name] = {"kind": "f32", "shape": shape, "data": [offset, len(raw)]}
                float_count += 1
            print(
                f"transformer tensor {tensor_index}/{len(names)} {name} {tuple(shape)}",
                flush=True,
            )

    header = {
        "format": "tinyworld-transformer-q8-v1",
        "checkpoint_step": step,
        "config": {
            key: config[key]
            for key in (
                "vocab_size",
                "hidden_size",
                "num_hidden_layers",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "rms_norm_eps",
                "max_position_embeddings",
                "rope_theta",
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
            )
        },
        "grammar": {
            "fsq_codebook_size": 5**6,
            "tokens_per_frame": 64,
            "frame_start_token_id": 5**6 + 3,
            "document_tokens": 4162,
            "frames": 64,
        },
        "tensors": tensors,
    }
    encoded_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded_header)))
        handle.write(encoded_header)
        handle.write(payload)
    return {
        "path": destination.name,
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
        "quantized_tensors": quantized_count,
        "float_tensors": float_count,
        "source_sha256": sha256(source),
        "config": header["config"],
        "grammar": header["grammar"],
    }


class DecoderWrapper(torch.nn.Module):
    def __init__(self, decoder: torch.nn.Module) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)


def export_decoder(checkpoint_path: Path, destination: Path) -> dict[str, object]:
    import sys

    project_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project_root))
    from tinyworld.fsq_autoencoder import FSQAutoencoder, FSQAutoencoderConfig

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
    autoencoder = FSQAutoencoder(config).eval()
    autoencoder.load_state_dict(checkpoint["model"], strict=True)
    wrapper = DecoderWrapper(autoencoder.decoder).eval()
    example = torch.zeros(1, len(config.levels), config.latent_size, config.latent_size)
    destination.parent.mkdir(parents=True, exist_ok=True)
    print("exporting FSQ decoder ONNX", flush=True)
    torch.onnx.export(
        wrapper,
        (example,),
        destination,
        input_names=["latents"],
        output_names=["logits"],
        dynamic_axes={"latents": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
    )
    model = onnx.load(destination)
    onnx.checker.check_model(model)
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20_260_719)
    test_latents = rng.choice(
        np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32),
        size=(2, len(config.levels), config.latent_size, config.latent_size),
    )
    with torch.inference_mode():
        expected = wrapper(torch.from_numpy(test_latents)).numpy()
    actual = session.run(["logits"], {"latents": test_latents})[0]
    maximum_error = float(np.max(np.abs(actual - expected)))
    if maximum_error > 2e-4:
        raise RuntimeError(f"decoder ONNX parity failed: max abs error {maximum_error}")
    parameter_count = sum(parameter.numel() for parameter in wrapper.parameters())
    return {
        "path": destination.name,
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
        "source_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "parameter_count": parameter_count,
        "latent_shape": [config.latent_size, config.latent_size, len(config.levels)],
        "levels": list(config.levels),
        "onnx_cpu_max_abs_error": maximum_error,
    }


def main() -> None:
    args = parse_args()
    hf_dir = args.hf_model.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    transformer_path = output_dir / f"physics-transformer-step{args.checkpoint_step:07d}.q8"
    transformer = export_transformer(hf_dir, transformer_path, args.checkpoint_step)
    manifest_path = output_dir / "manifest.json"
    if args.transformer_only:
        if not manifest_path.exists():
            raise FileNotFoundError("--transformer-only requires an existing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["checkpoint_step"] = args.checkpoint_step
        manifest["transformer"] = transformer
    else:
        if args.fsq_checkpoint is None:
            raise ValueError("--fsq-checkpoint is required unless --transformer-only is set")
        fsq_checkpoint = args.fsq_checkpoint.expanduser().resolve()
        decoder_path = output_dir / "fsq-decoder.onnx"
        decoder = export_decoder(fsq_checkpoint, decoder_path)
        existing = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )
        manifest = {
            "format": "tinyworld-webgpu-bundle-v1",
            "checkpoint_step": args.checkpoint_step,
            "transformer": transformer,
            "decoder": decoder,
        }
        if "codec" in existing:
            manifest["codec"] = existing["codec"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
