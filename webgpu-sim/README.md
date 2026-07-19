# Tiny World browser sampler

This directory is a dependency-free static site suitable for GitHub Pages. The
50.62M-parameter transformer and the complete 5.98M-parameter FSQ encoder and
decoder run locally through hand-written WebGPU compute shaders. ONNX Runtime is
not loaded by the app; its WASM decoder remains in `fsq-decoder.js` only as the
correctness/performance baseline used by the benchmark.

## Run locally

From the repository root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory webgpu-sim
```

Open <http://127.0.0.1:8765/> in a current Chrome browser and select **Load local
model**. The app runs a transformer-logit parity check plus an end-to-end FSQ
check before enabling sampling. The expected healthy log includes:

```text
Transformer parity · top-1 match; top-16 overlap 16/16
FSQ parity · encoder 64/64 exact tokens; decoder mean |Δ| 2.55e-6 · max 3.24e-5
```

## FSQ implementation

`fsq-webgpu.js` implements the trained graph directly:

- NCHW 2D convolution, including 1×1 shortcuts
- GroupNorm and SiLU
- 2×2 average-pool downsampling
- nearest-neighbor upsampling followed by 3×3 convolution
- six-channel, five-level finite scalar quantization
- GPU readback and 256×256 RGB reconstruction

Weights live in one aligned f32 bundle, `model/fsq-codec-f32.bin`. The exporter
is `tools/export_fsq_webgpu.py`; exact PyTorch fixtures come from
`tools/export_fsq_parity.py`.

## Measured performance

On an Apple M3 Max with headless Chrome 145, the final combined benchmark (both
WebGPU and WASM baselines resident) measured a warm 64-frame decode at a median
**7.412 s** using the hand-written WebGPU runtime and **20.116 s** using the
verified single-threaded ONNX/WASM decoder: **2.71× faster**, or 8.63 vs 3.18
decoded frames/s. A warm single-frame encode took **75.3 ms** on WebGPU versus
**220.4 ms** in ONNX/WASM: **2.93× faster**, or 13.3 vs 4.54 frames/s. Both
encoders produced the same 64 tokens.

WebGPU timing on this battery-powered laptop varied substantially with GPU
state: an earlier codec-only run decoded 64 frames in 2.831 s (7.10× faster than
WASM). The combined, reproducible result above is the conservative figure and
does not cherry-pick that faster run.

These are end-to-end codec timings: GPU/CPU execution, GPU readback,
sigmoid-to-RGBA conversion, and `ImageBitmap` creation are included. Network
download and one-time model initialization are excluded. Reproduce them while
the local server is running with:

```bash
node webgpu-sim/tools/benchmark_codec.mjs
```

The script performs three complete decode passes, logs setup progress, closes
Chromium in a `finally` block, and has a 120-second hard timeout.
