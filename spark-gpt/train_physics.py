#!/usr/bin/env python3
"""Train spark-gpt directly on online FSQ-tokenized rigid-ball videos."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("WANDB_SILENT", "true")

import torch
import torch.distributed as dist
import torch.nn.functional as F

from physics_online import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    FRAME_START_TOKEN_ID,
    FSQ_CODEBOOK_SIZE,
    LOSS_TOKENS_PER_DOCUMENT,
    PAD_TOKEN_ID,
    PHYSICS_VOCAB_SIZE,
    TOKENS_PER_DOCUMENT,
    OnlinePhysicsBatcher,
    PhysicsVideoConfig,
    file_sha256,
)
from train import (
    ByteLM,
    ModelConfig,
    apply_mup_init,
    build_optimizer,
    cosine_with_warmup,
    export_unfused_state_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsq-checkpoint", type=Path, required=True)
    parser.add_argument("--run-name", default="physics-fsq-50m-1b")
    parser.add_argument("--target-tokens", type=int, default=1_000_000_000)

    # Eleven default-width blocks keep the expanded 15,629-token model at
    # 50.62M parameters. Sixteen blocks would be 66.36M after expanding the
    # original byte vocabulary.
    parser.add_argument("--model-layers", type=int, default=11)
    parser.add_argument("--model-dim", type=int, default=512)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=1536)
    parser.add_argument("--rope-theta", type=float, default=1_000_000.0)
    parser.add_argument(
        "--max-position-embeddings", type=int, default=TOKENS_PER_DOCUMENT
    )

    parser.add_argument("--mup-base-dim", type=int, default=256)
    parser.add_argument("--mup-emb-std", type=float, default=0.02)
    parser.add_argument("--mup-hidden-std", type=float, default=0.02)
    parser.add_argument("--muon-lr", type=float, default=4e-3)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--adamw-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.02)
    parser.add_argument("--lr-decay-factor", type=float, default=0.1)

    parser.add_argument("--documents-per-batch", type=int, default=12)
    parser.add_argument("--physics-workers", type=int, default=8)
    parser.add_argument("--physics-prefetch-factor", type=int, default=2)
    parser.add_argument("--fsq-encode-chunk-size", type=int, default=64)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--compile-fsq-encoder", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=20_260_718)
    parser.add_argument("--empty-probability", type=float, default=0.005)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb-project", default="tiny-world-model")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-run-id", default="")
    parser.add_argument("--wandb-tags", default="physics,fsq,spark-gpt,ddp")
    return parser.parse_args()


def _physics_tokenizer_json() -> dict[str, Any]:
    code_vocab = {f"<vq_{index:05d}>": index for index in range(FSQ_CODEBOOK_SIZE)}
    special_tokens = {
        "<bos>": BOS_TOKEN_ID,
        "<eos>": EOS_TOKEN_ID,
        "<pad>": PAD_TOKEN_ID,
        "<frame_start>": FRAME_START_TOKEN_ID,
    }
    vocab = {**code_vocab, **special_tokens}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": token_id,
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for token, token_id in special_tokens.items()
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<pad>",
        },
    }


def export_physics_hf(model: ByteLM, output_dir: Path, tokenizer_info: dict[str, Any]) -> None:
    """Export a stock Qwen3 model plus a transparent visual-token vocabulary."""
    from safetensors.torch import save_file

    config = model.config
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = {
        (key if key == "lm_head.weight" else "model." + key): value.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        for key, value in export_unfused_state_dict(model).items()
    }
    save_file(
        weights,
        str(output_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    hf_config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "intermediate_size": config.intermediate_size,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": config.rms_norm_eps,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": config.rope_theta,
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "torch_dtype": "float32",
    }
    (output_dir / "config.json").write_text(
        json.dumps(hf_config, indent=2), encoding="utf-8"
    )
    (output_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": BOS_TOKEN_ID,
                "eos_token_id": EOS_TOKEN_ID,
                "pad_token_id": PAD_TOKEN_ID,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "tokenizer.json").write_text(
        json.dumps(_physics_tokenizer_json()), encoding="utf-8"
    )
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "additional_special_tokens": ["<frame_start>"],
                "model_max_length": config.max_position_embeddings,
                "clean_up_tokenization_spaces": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "additional_special_tokens": ["<frame_start>"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "visual_tokenizer.json").write_text(
        json.dumps(tokenizer_info, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.attention_heads % args.kv_heads:
        raise ValueError("--attention-heads must be divisible by --kv-heads")
    if args.target_tokens < 1:
        raise ValueError("--target-tokens must be positive")
    if args.max_position_embeddings < LOSS_TOKENS_PER_DOCUMENT:
        raise ValueError(
            f"--max-position-embeddings must be at least {LOSS_TOKENS_PER_DOCUMENT}"
        )

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    is_main = rank == 0
    if not torch.cuda.is_available():
        raise RuntimeError("train_physics.py requires CUDA and FlashAttention")
    if distributed:
        torch.cuda.set_device(0)
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    device = torch.device("cuda")

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    loss_tokens_per_rank_step = args.documents_per_batch * LOSS_TOKENS_PER_DOCUMENT
    global_loss_tokens_per_step = loss_tokens_per_rank_step * world_size
    steps_total = math.ceil(args.target_tokens / global_loss_tokens_per_step)
    selected_loss_tokens = steps_total * global_loss_tokens_per_step
    selected_documents = steps_total * args.documents_per_batch * world_size
    video_config = PhysicsVideoConfig(empty_probability=args.empty_probability)
    checkpoint_path = args.fsq_checkpoint.expanduser().resolve()
    checkpoint_hash = file_sha256(checkpoint_path)
    if distributed:
        gathered_hashes: list[str | None] = [None] * world_size
        dist.all_gather_object(gathered_hashes, checkpoint_hash)
        if len(set(gathered_hashes)) != 1:
            raise RuntimeError(f"FSQ checkpoints differ across ranks: {gathered_hashes}")

    config = ModelConfig(
        vocab_size=PHYSICS_VOCAB_SIZE,
        hidden_size=args.model_dim,
        num_hidden_layers=args.model_layers,
        intermediate_size=args.intermediate_size,
        num_attention_heads=args.attention_heads,
        num_key_value_heads=args.kv_heads,
        head_dim=args.head_dim,
        max_position_embeddings=args.max_position_embeddings,
        rope_theta=args.rope_theta,
    )
    model = ByteLM(config).to(device)
    mup_summary = apply_mup_init(
        model,
        base_dim=args.mup_base_dim,
        emb_std=args.mup_emb_std,
        hidden_std=args.mup_hidden_std,
    )
    raw_model = model
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[0])
    if args.compile:
        model = torch.compile(model, mode="default", dynamic=False)
    optimizer, optimizer_summary = build_optimizer(model, args)
    warmup_steps = max(10, math.ceil(args.warmup_frac * steps_total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_with_warmup(
            step,
            warmup_steps=warmup_steps,
            total_steps=steps_total,
            min_lr_ratio=args.lr_decay_factor,
        ),
    )

    run_dir = Path("checkpoints") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(parameter.numel() for parameter in raw_model.parameters())
    fingerprint = {
        "data_mode": "online_physics_fsq",
        "fsq_checkpoint_sha256": checkpoint_hash,
        "data_seed": args.data_seed,
        "empty_probability": args.empty_probability,
        "documents_per_batch": args.documents_per_batch,
        "loss_tokens_per_document": LOSS_TOKENS_PER_DOCUMENT,
        "world_size": world_size,
        "steps_total": steps_total,
        "model_config": asdict(config),
    }

    start_step = 0
    if args.resume:
        checkpoints = sorted(run_dir.glob("ckpt_step*.pt"))
        if checkpoints:
            checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
            if checkpoint["fingerprint"] != fingerprint:
                raise ValueError(
                    f"resume fingerprint mismatch: {checkpoint['fingerprint']} vs {fingerprint}"
                )
            raw_model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_step = int(checkpoint["step"])
            if is_main:
                print(
                    json.dumps(
                        {
                            "event": "resume",
                            "from": str(checkpoints[-1]),
                            "step": start_step,
                        }
                    ),
                    flush=True,
                )
    if distributed:
        steps_by_rank: list[int | None] = [None] * world_size
        dist.all_gather_object(steps_by_rank, start_step)
        if len(set(steps_by_rank)) != 1:
            raise RuntimeError(f"ranks disagree on resume step: {steps_by_rank}")

    setup_started = time.perf_counter()
    batcher = OnlinePhysicsBatcher(
        checkpoint_path=checkpoint_path,
        steps_total=steps_total,
        start_step=start_step,
        documents_per_batch=args.documents_per_batch,
        rank=rank,
        world_size=world_size,
        data_seed=args.data_seed,
        video_config=video_config,
        workers=args.physics_workers,
        prefetch_factor=args.physics_prefetch_factor,
        encode_chunk_size=args.fsq_encode_chunk_size,
        compile_encoder=args.compile_fsq_encoder,
        device=device,
    )
    tokenizer_info = batcher.description()
    setup_seconds = time.perf_counter() - setup_started
    config_payload = {
        "args": {**vars(args), "fsq_checkpoint": str(checkpoint_path)},
        "model_config": asdict(config),
        "parameter_count": parameter_count,
        "mup": mup_summary,
        "optimizer": optimizer_summary,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "tokenizer": tokenizer_info,
        "selected_documents": selected_documents,
        "requested_loss_tokens": args.target_tokens,
        "selected_loss_tokens": selected_loss_tokens,
        "loss_tokens_per_rank_step": loss_tokens_per_rank_step,
        "global_loss_tokens_per_step": global_loss_tokens_per_step,
        "steps_total": steps_total,
        "warmup_steps": warmup_steps,
        "world_size": world_size,
        "rank": rank,
        "setup_seconds": setup_seconds,
    }
    if is_main:
        print(json.dumps(config_payload, indent=2), flush=True)
        (run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2), encoding="utf-8"
        )

    wandb_run = None
    if args.wandb and is_main:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_run_name or args.run_name,
            id=args.wandb_run_id or None,
            resume="allow" if args.wandb_run_id else None,
            tags=[tag for tag in args.wandb_tags.split(",") if tag],
            config=config_payload,
        )
        wandb.define_metric("train/tokens")
        wandb.define_metric("*", step_metric="train/tokens")
        print(
            json.dumps(
                {"event": "wandb", "run_id": wandb_run.id, "url": wandb_run.url}
            ),
            flush=True,
        )

    def save_resumable(step: int) -> None:
        torch.save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "fingerprint": fingerprint,
            },
            run_dir / f"ckpt_step{step:07d}.pt",
        )
        if is_main:
            export_physics_hf(
                raw_model, run_dir / f"hf_step{step:07d}", tokenizer_info
            )

    def forward_backward(batch) -> Tensor:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(
                batch.input_ids,
                batch.position_ids,
                batch.cu_seqlens,
                LOSS_TOKENS_PER_DOCUMENT,
            )
            loss = F.cross_entropy(logits.float(), batch.target_ids)
        loss.backward()
        return loss.detach()

    # Compile both the encoder and transformer with a real first batch, then
    # reuse that exact batch for step one so online data is never discarded.
    first_batch = None
    if start_step < steps_total:
        prewarm_started = time.perf_counter()
        first_batch = batcher.next_batch()
        warm_loss = forward_backward(first_batch)
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if is_main:
            print(
                json.dumps(
                    {
                        "event": "prewarm",
                        "elapsed_seconds": time.perf_counter() - prewarm_started,
                        "warm_loss": float(warm_loss.float().item()),
                        "cpu_wait_seconds": first_batch.cpu_wait_seconds,
                        "fsq_encode_seconds": first_batch.encode_seconds,
                    }
                ),
                flush=True,
            )

    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started_at = time.perf_counter()
    total_tokens_per_rank = start_step * loss_tokens_per_rank_step
    session_start_tokens = total_tokens_per_rank
    last_log_time = started_at
    last_log_tokens = total_tokens_per_rank
    interval_cpu_wait = 0.0
    interval_encode = 0.0
    interval_empty = 0
    session_empty = 0
    session_documents = 0
    ball_histogram = torch.zeros(7, dtype=torch.long)
    metrics_file = (
        (run_dir / "metrics.jsonl").open(
            "a" if start_step else "w", encoding="utf-8"
        )
        if is_main
        else None
    )

    for step in range(start_step + 1, steps_total + 1):
        batch = first_batch if first_batch is not None else batcher.next_batch()
        first_batch = None
        interval_cpu_wait += batch.cpu_wait_seconds
        interval_encode += batch.encode_seconds
        interval_empty += batch.empty_documents
        session_empty += batch.empty_documents
        session_documents += args.documents_per_batch
        ball_histogram += torch.bincount(batch.ball_counts, minlength=7)

        optimizer.zero_grad(set_to_none=True)
        loss = forward_backward(batch)
        optimizer.step()
        scheduler.step()
        total_tokens_per_rank += loss_tokens_per_rank_step

        should_log = step == start_step + 1 or step % args.log_every == 0 or step == steps_total
        if should_log:
            torch.cuda.synchronize()
            now = time.perf_counter()
            global_tokens = total_tokens_per_rank * world_size
            averaged_loss = loss.clone()
            if distributed:
                dist.all_reduce(averaged_loss)
                averaged_loss /= world_size
            record = {
                "step": step,
                "total_steps": steps_total,
                "loss": float(averaged_loss.float().item()),
                "global_total_tokens": global_tokens,
                "requested_target_tokens": args.target_tokens,
                "elapsed_seconds": now - started_at,
                "window_tokens_per_second": (
                    (total_tokens_per_rank - last_log_tokens)
                    * world_size
                    / max(1e-9, now - last_log_time)
                ),
                "global_tokens_per_second": (
                    (total_tokens_per_rank - session_start_tokens)
                    * world_size
                    / max(1e-9, now - started_at)
                ),
                "lr": optimizer.param_groups[0]["lr"],
                "peak_cuda_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
                "rank0_cpu_wait_seconds_since_log": interval_cpu_wait,
                "rank0_fsq_encode_seconds_since_log": interval_encode,
                "rank0_empty_documents_since_log": interval_empty,
                "rank0_empty_fraction_session": session_empty / max(1, session_documents),
                "rank0_ball_count_histogram_session": ball_histogram.tolist(),
            }
            if is_main:
                print(json.dumps(record), flush=True)
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss": record["loss"],
                            "train/tokens_per_sec": record["window_tokens_per_second"],
                            "train/lr": record["lr"],
                            "train/peak_cuda_memory_gb": record["peak_cuda_memory_gb"],
                            "data/cpu_wait_seconds_since_log": interval_cpu_wait,
                            "data/fsq_encode_seconds_since_log": interval_encode,
                            "data/empty_fraction_session_rank0": record[
                                "rank0_empty_fraction_session"
                            ],
                            "train/step": step,
                            "train/tokens": global_tokens,
                        }
                    )
            last_log_time = now
            last_log_tokens = total_tokens_per_rank
            interval_cpu_wait = 0.0
            interval_encode = 0.0
            interval_empty = 0

        if args.save_every and step % args.save_every == 0:
            save_resumable(step)
            if is_main:
                print(json.dumps({"event": "checkpoint", "step": step}), flush=True)

    torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started_at
    summary = {
        "event": "finished",
        "elapsed_seconds": elapsed_seconds,
        "requested_target_tokens": args.target_tokens,
        "global_total_tokens": total_tokens_per_rank * world_size,
        "global_tokens_per_second": (
            (total_tokens_per_rank - session_start_tokens)
            * world_size
            / max(1e-9, elapsed_seconds)
        ),
        "peak_cuda_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "world_size": world_size,
        "parameter_count": parameter_count,
    }
    if is_main:
        metrics_file.close()
        if args.save_final:
            torch.save(raw_model.state_dict(), run_dir / "model_final.pt")
            export_physics_hf(raw_model, run_dir / "hf", tokenizer_info)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary), flush=True)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "final/tokens_per_sec": summary["global_tokens_per_second"],
                    "train/tokens": summary["global_total_tokens"],
                }
            )
            wandb_run.finish()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
