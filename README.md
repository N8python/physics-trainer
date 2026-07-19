# tinyWorldModel

This project trains compact convolutional autoencoders with Finite Scalar
Quantization (FSQ) bottlenecks on 100,000 procedurally generated `256 x 256`
toy-shape images.

Each of the six latent channels has five values, yielding an implicit per-token
vocabulary of `5^6 = 15,625` without a learned codebook or auxiliary quantizer
loss. The encoder/decoder follows the residual convolutional tokenizer used by
MaskGIT and the FSQ paper. Two completed Alice runs are included:

| Bottleneck | Parameters | Base channels | Residual blocks | Validation PSNR |
| --- | ---: | ---: | ---: | ---: |
| `4 x 4 x 6` | 1,827,585 | 24 | 1 | 24.58 dB |
| `8 x 8 x 6` | 5,977,257 | 32 | 2 | 31.94 dB |

On Alice:

```bash
cd ~/tinyWorldModel
python3 scripts/prepare_splits.py
PYTHONPATH=. ~/krea2Inference/comfyui-cu130/bin/python \
  scripts/train_fsq_autoencoder.py \
  --run-dir runs/fsq_8x8x6_5p98m \
  --epochs 15 \
  --batch-size 256 \
  --latent-size 8 \
  --base-channels 32 \
  --num-res-blocks 2
```

See [TRAINING_RESULTS.md](TRAINING_RESULTS.md) for the `4 x 4 x 6` run and
[TRAINING_RESULTS_8X8.md](TRAINING_RESULTS_8X8.md) for the `8 x 8 x 6` run,
validation metrics, comparison, and remote artifact paths.

## Static WebGPU sampler

`webgpu-sim/` contains a GitHub Pages-compatible browser app for the trained
physics transformer. Both the transformer and the full FSQ encoder/decoder use
hand-written WebGPU compute shaders; no backend receives prompts or video.
See [webgpu-sim/README.md](webgpu-sim/README.md) for local serving, parity, and
the reproducible WebGPU-versus-WASM benchmark.

## On-the-fly fixed-circle training

The fixed-circle variant generates fresh training scenes in DataLoader workers:
0-6 non-overlapping circles, a fixed 16-pixel radius, and the original count and
unique-color selection logic. Validation is a fixed deterministic procedural
stream, and no generated image dataset is written to disk.

```bash
cd ~/tinyWorldModel
PYTHONPATH=. ~/krea2Inference/comfyui-cu130/bin/python \
  scripts/train_fsq_autoencoder.py \
  --online-fixed-circles \
  --run-dir runs/fsq_8x8x6_5p98m_circles_r16_online \
  --epochs 15 \
  --batch-size 256 \
  --num-workers 4 \
  --latent-size 8 \
  --base-channels 32 \
  --num-res-blocks 2 \
  --circle-radius 16
```

The renderer precomputes anti-aliased color stamps and sends compact `uint8`
batches from persistent workers, converting to floating point on the GPU. Run
`scripts/benchmark_online_circles.py` to measure loader-only throughput.

### Physics specialization

The physics-specialized continuation initializes from the preserved epoch-11
fixed-circle checkpoint and trains for three fresh epochs. Every five generated
examples contain four randomly timed frames from one 8-second rigid-body
simulation plus one image from the original static distribution. Physics scenes
contain 1-6 circles uniformly, use 120 Hz integration, and retain the six-color
no-repeat rule.

```bash
cd ~/tinyWorldModel
PYTHONPATH=.vendor:. ~/krea2Inference/comfyui-cu130/bin/python \
  scripts/train_fsq_autoencoder.py \
  --online-physics-circles \
  --initial-checkpoint \
    runs/fsq_8x8x6_5p98m_circles_r16_online/video_eval/epoch11_video_test_snapshot.pt \
  --run-dir runs/fsq_8x8x6_5p98m_circles_r16_physics_mix_e11 \
  --epochs 3 \
  --batch-size 256 \
  --num-workers 4 \
  --latent-size 8 \
  --base-channels 32 \
  --num-res-blocks 2 \
  --circle-radius 16 \
  --learning-rate 1e-4 \
  --warmup-steps 100
```

The physics pipeline uses cached quarter-pixel antialiased stamps rather than
full-canvas supersampling. `scripts/benchmark_physics_mix.py` measures sustained
loader throughput; four workers reach roughly 12,400 images/second on Alice.

## Physics-video reconstruction

The `8 x 8 x 6` model was also evaluated frame-by-frame on a deterministic
8-second rigid-body scene containing all six colors and all three shape types:

```bash
cd ~/tinyWorldModel
PYTHONPATH=.vendor:. ~/krea2Inference/comfyui-cu130/bin/python \
  scripts/make_physics_reconstruction_video.py
```

Use `--scene large-circles-squares` for the three-circle/three-square variant
with radii from 28 to 36 pixels.

The simulation advances at 120 Hz and emits 64 frames at 8 fps. See
[VIDEO_EVAL_RESULTS.md](VIDEO_EVAL_RESULTS.md) for the exact seed, velocities,
reconstruction metrics, and artifact paths.
