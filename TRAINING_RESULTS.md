# FSQ autoencoder training results

The completed Alice run is stored at:

```text
/home/nathanbreslow/tinyWorldModel/runs/fsq_4x4x6
```

## Data split

- Train: 90,000 images
- Validation: 10,000 images
- Seed: `20260717`
- Stratification: exact 90/10 split within every 0-6 shape-count bucket

The split lists are under `data/toy_shapes_100k/splits/` and reference the
original PNGs without copying them.

## Model

- Input/output: `256 x 256 x 3` RGB
- Encoder/decoder: MaskGIT-style GroupNorm + Swish residual convolutional stack
- Base channels: 24
- Channel multipliers: `[1, 1, 2, 2, 4, 4, 4]`
- Residual blocks per level: 1
- Downsampling: 2x average pooling
- Upsampling: 2x nearest-neighbor resize followed by a 3x3 convolution
- FSQ latent: `4 x 4 x 6`
- Levels: `[5, 5, 5, 5, 5, 5]`
- Implicit vocabulary: `5^6 = 15,625` codes per spatial token
- Tokens per image: 16
- Trainable parameters: 1,827,585

FSQ uses the paper's bounded-tanh quantizer, round straight-through estimator,
and normalized discrete values `{-1, -0.5, 0, 0.5, 1}`. It has no learned
codebook and no commitment or codebook loss.

## Training

- Epochs: 15
- Optimizer steps: 5,265
- Batch size: 256
- Precision: bfloat16
- Optimizer: AdamW, betas `(0.9, 0.95)`, weight decay `1e-4`
- Learning rate: `3e-4` peak, 500-step warmup, cosine decay to `1e-5`
- Objective: foreground-weighted per-channel binary cross entropy
- Peak allocated GPU memory: 37.17 GiB
- Steady throughput: about 125.6 images/second

## Final validation

Evaluated on all 10,000 held-out images:

- Weighted loss: 0.0326321
- Mean absolute error: 0.0078003
- Mean squared error: 0.00348537
- PSNR: 24.5775 dB
- Foreground MAE: 0.0484117
- Background MAE: 0.00431453
- Codes used: 12,875 / 15,625 (82.4%)
- Code perplexity: 6,273.63

Every one of the five scalar levels was used in every latent dimension. The
best checkpoint was independently reloaded and reproduced the full validation
metrics and exact `4 x 4 x 6` discrete latent constraints.

## Artifacts

```text
runs/fsq_4x4x6/checkpoints/best.pt
runs/fsq_4x4x6/checkpoints/latest.pt
runs/fsq_4x4x6/config.json
runs/fsq_4x4x6/metrics.jsonl
runs/fsq_4x4x6/validation_latest.json
runs/fsq_4x4x6/previews/epoch_001.png ... epoch_015.png
```

The final checkpoint SHA-256 is:

```text
2518d92059bb7fcd4bc78386ca9024ee1356dd15edecd810779028905e8579f0
```

## References

- FSQ paper: https://arxiv.org/abs/2309.15505
- MaskGIT tokenizer/config source: https://github.com/google-research/maskgit
