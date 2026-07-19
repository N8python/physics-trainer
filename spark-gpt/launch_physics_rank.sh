#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( "$1" != "0" && "$1" != "1" ) ]]; then
  echo "usage: $0 <node-rank: 0|1>" >&2
  exit 2
fi

node_rank="$1"
project_root="/home/nathanbreslow/tinyWorldModel"
trainer_root="${project_root}/spark-gpt"
python_bin="/home/nathanbreslow/venvs/nanogpt-speedrun/bin/python"
run_name="physics-fsq-50m-1b"
checkpoint="${project_root}/runs/fsq_8x8x6_5p98m_circles_r16_physics_mix_e11/checkpoints/best.pt"

cd "${trainer_root}"
mkdir -p logs

export PYTHONPATH="${project_root}:${trainer_root}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_SOCKET_IFNAME="enp1s0f1np1"
export GLOO_SOCKET_IFNAME="enp1s0f1np1"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=4

"${python_bin}" -m torch.distributed.run \
  --nnodes 2 \
  --node-rank "${node_rank}" \
  --nproc-per-node 1 \
  --master-addr 192.168.100.10 \
  --master-port 29500 \
  train_physics.py \
  --fsq-checkpoint "${checkpoint}" \
  --run-name "${run_name}" \
  --target-tokens 1000000000 \
  --model-layers 11 \
  --model-dim 512 \
  --attention-heads 4 \
  --kv-heads 2 \
  --head-dim 128 \
  --intermediate-size 1536 \
  --max-position-embeddings 4162 \
  --documents-per-batch 12 \
  --physics-workers 8 \
  --physics-prefetch-factor 2 \
  --fsq-encode-chunk-size 64 \
  --empty-probability 0.005 \
  --save-every 1000 \
  --log-every 20 \
  --wandb \
  --wandb-project tiny-world-model \
  --wandb-run-name physics-fsq-50m-1b \
  --wandb-run-id physics-fsq-50m-1b-20260718 \
  --wandb-tags physics,fsq,spark-gpt,ddp,alice,bob \
  --resume \
  --save-final \
  2>&1 | tee -a "logs/${run_name}_rank${node_rank}.log"
