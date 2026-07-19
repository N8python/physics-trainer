# Physics-video reconstruction

The trained `8 x 8 x 6` FSQ autoencoder was tested on a deterministic rigid-body
scene that was not part of the still-image training distribution.

## Setup

- Seed: `20260718`
- Duration and sampling: 8 seconds, 64 frames at 8 fps
- Physics integration: 120 Hz (15 substeps per sampled frame)
- Scene: two circles, two triangles, and two squares on a white background
- Colors: red, blue, green, yellow, cyan, and magenta, used exactly once
- Motion: every body has a nonzero random translational velocity and a nonzero
  random angular velocity; shapes collide elastically with each other and the
  image boundaries
- Checkpoint: `runs/fsq_8x8x6_5p98m/checkpoints/best.pt`
- Checkpoint SHA-256:
  `771087d2db3b1c9d8dc9b00df64ef668ae250e4412db3157a665373e0d9b71f1`
- Model: 5,977,257 parameters, `8 x 8 x 6` FSQ bottleneck, five levels per
  scalar, implicit vocabulary size 15,625

## Results

| Metric | Result |
| --- | ---: |
| Mean absolute error | 0.006211 |
| Mean squared error | 0.002849 |
| Sequence PSNR | 25.45 dB |
| Per-frame PSNR range | 22.32-28.98 dB |
| Distinct FSQ codes used | 2,800 / 15,625 (17.92%) |
| Video code perplexity | 2,378.65 |

All five scalar levels were exercised in each of the six latent dimensions.
The reconstruction preserves the objects' colors, identities, positions, and
motion, with the expected softening around high-contrast moving edges.

## Artifacts

On Alice, the PNG sequences, exact body parameters, metrics, contact sheet, and
H.264 comparison video are under:

```text
/home/nathanbreslow/tinyWorldModel/runs/fsq_8x8x6_5p98m/video_eval/physics_seed_20260718
```

The comparison video is `ground_truth_vs_fsq.mp4`: 512 x 292, 8 fps, 64 frames,
and exactly 8.0 seconds long. The complete metadata is in `video_metrics.json`.

## Large circles and squares variant

A second run uses three circles and three squares, with no triangles. The six
distinct colors, seed, velocities, physics rate, video duration, sampling rate,
and checkpoint are otherwise configured identically. Shape radii are sampled
from 28 to 36 pixels instead of 18 to 26 pixels.

| Metric | Result |
| --- | ---: |
| Mean absolute error | 0.009650 |
| Sequence PSNR | 23.08 dB |
| Per-frame PSNR range | 21.12-25.31 dB |
| Distinct FSQ codes used | 2,485 / 15,625 (15.90%) |
| Video code perplexity | 2,063.92 |

The corresponding Alice artifact directory is:

```text
/home/nathanbreslow/tinyWorldModel/runs/fsq_8x8x6_5p98m/video_eval/physics_large_circles_squares_seed_20260718
```
