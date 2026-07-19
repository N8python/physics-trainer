# 8 x 8 FSQ autoencoder training results

The completed Alice run is stored at:

```text
/home/nathanbreslow/tinyWorldModel/runs/fsq_8x8x6_5p98m
```

## Data split

- Train: 90,000 images
- Validation: 10,000 images
- Seed: `20260717`
- Stratification: exact 90/10 split within every 0-6 shape-count bucket

This is the same split used for the completed `4 x 4 x 6` experiment. The
split lists under `data/toy_shapes_100k/splits/` reference the original PNGs
without copying them.

## Model

- Input/output: `256 x 256 x 3` RGB
- Encoder/decoder: MaskGIT-style GroupNorm + Swish residual convolutional stack
- Base channels: 32
- Channel multipliers: `[1, 1, 2, 2, 4, 4, 4]`
- Residual blocks per level: 2
- Downsampling: five 2x average-pooling stages
- Upsampling: five 2x nearest-neighbor stages followed by 3x3 convolutions
- Same-resolution decoder refinement: one additional 3x3 convolution
- FSQ latent: `8 x 8 x 6`
- Levels: `[5, 5, 5, 5, 5, 5]`
- Implicit vocabulary: `5^6 = 15,625` codes per spatial token
- Tokens per image: 64
- Trainable parameters: 5,977,257

The same learned-layer inventory as the exact 5.98M-parameter configuration is
retained while using five rather than six spatial downsampling stages. FSQ uses
the paper's bounded-tanh quantizer, round straight-through estimator, and
normalized values `{-1, -0.5, 0, 0.5, 1}`. It has no learned codebook and no
commitment or codebook loss.

## Training

- Epochs: 15
- Optimizer steps: 5,265
- Batch size: 256
- Precision: bfloat16
- Optimizer: AdamW, betas `(0.9, 0.95)`, weight decay `1e-4`
- Learning rate: `3e-4` peak, 500-step warmup, cosine decay to `1e-5`
- Objective: foreground-weighted per-channel binary cross entropy
- Peak allocated GPU memory: 78.09 GiB
- Steady throughput: about 57.2 images/second
- Total training and epoch-validation time: 24,718.95 seconds (6h 51m 59s)

## Best checkpoint validation

Epoch 15 had the lowest weighted validation loss and is stored as `best.pt`.
An independent strict reload evaluated all 10,000 held-out images and produced:

- Weighted loss: 0.0138677
- Mean absolute error: 0.00184752
- Mean squared error: 0.000639153
- PSNR: 31.9440 dB
- Foreground MAE: 0.0169567
- Background MAE: 0.000550621
- Codes used: 13,251 / 15,625 (84.81%)
- Code perplexity: 6,039.28

Epoch 14 had the highest in-training validation PSNR at 32.0064 dB, while
epoch 15 won the foreground-weighted checkpoint criterion. The independent
reload confirmed exactly 5,977,257 parameters, a channels-first `6 x 8 x 8`
latent tensor, an `8 x 8` token grid, strict state-dict compatibility, and all
five scalar values in every latent dimension.

Small differences between the in-training and independent bfloat16 validation
figures are expected from GPU kernel nondeterminism. Both passes covered all
10,000 validation images.

## Comparison with the 4 x 4 run

The `8 x 8 x 6`, 5.98M-parameter checkpoint compared with the completed
`4 x 4 x 6`, 1.83M-parameter checkpoint:

| Metric | 4 x 4 / 1.83M | 8 x 8 / 5.98M | Change |
| --- | ---: | ---: | ---: |
| Parameters | 1,827,585 | 5,977,257 | 3.27x |
| Tokens per image | 16 | 64 | 4x |
| Weighted loss | 0.0326321 | 0.0138677 | 57.5% lower |
| MAE | 0.0078003 | 0.00184752 | 76.3% lower |
| MSE | 0.00348537 | 0.000639153 | 81.7% lower |
| PSNR | 24.5775 dB | 31.9440 dB | +7.37 dB |
| Foreground MAE | 0.0484117 | 0.0169567 | 65.0% lower |
| Background MAE | 0.00431453 | 0.000550621 | 87.2% lower |
| Codebook usage | 82.4% | 84.81% | +2.41 points |

This is a joint change in bottleneck spatial resolution and model capacity, so
the comparison does not isolate either factor by itself.

## Artifacts

```text
runs/fsq_8x8x6_5p98m/checkpoints/best.pt
runs/fsq_8x8x6_5p98m/checkpoints/latest.pt
runs/fsq_8x8x6_5p98m/config.json
runs/fsq_8x8x6_5p98m/metrics.jsonl
runs/fsq_8x8x6_5p98m/validation_latest.json
runs/fsq_8x8x6_5p98m/independent_validation.json
runs/fsq_8x8x6_5p98m/previews/epoch_001.png ... epoch_015.png
```

The best checkpoint is 69 MiB. Its SHA-256 is:

```text
771087d2db3b1c9d8dc9b00df64ef668ae250e4412db3157a665373e0d9b71f1
```

## References

- FSQ paper: https://arxiv.org/abs/2309.15505
- MaskGIT tokenizer/config source: https://github.com/google-research/maskgit
