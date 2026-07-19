"""A compact MaskGIT-style convolutional autoencoder with FSQ latents."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResBlock(nn.Module):
    """Pre-activation GroupNorm/Swish residual block used by MaskGIT's VQGAN."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels, eps=1e-6)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = self.shortcut(x)
        x = self.conv1(F.silu(self.norm1(x)))
        x = self.conv2(F.silu(self.norm2(x)))
        return x + residual


class Downsample(nn.Module):
    """The non-convolutional 2x downsampling selected in MaskGIT's config."""

    def forward(self, x: Tensor) -> Tensor:
        return F.avg_pool2d(x, kernel_size=2, stride=2)


class Upsample(nn.Module):
    """Optional nearest-neighbor 2x upsampling followed by a 3x3 convolution."""

    def __init__(self, channels: int, scale: bool = True) -> None:
        super().__init__()
        self.scale = scale
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        if self.scale:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class FSQ(nn.Module):
    """Finite Scalar Quantization from Mentzer et al., arXiv:2309.15505.

    The forward values are discrete while gradients flow through rounding via the
    straight-through estimator. Codes are normalized to [-1, 1], as in the paper.
    """

    def __init__(self, levels: tuple[int, ...] = (5, 5, 5, 5, 5, 5), eps: float = 1e-3) -> None:
        super().__init__()
        if not levels or any(level < 2 for level in levels):
            raise ValueError("FSQ levels must contain integers >= 2")
        self.levels_tuple = tuple(int(level) for level in levels)
        self.eps = float(eps)
        levels_tensor = torch.tensor(self.levels_tuple, dtype=torch.float32)
        basis = [1]
        for level in self.levels_tuple[:-1]:
            basis.append(basis[-1] * level)
        self.register_buffer("levels", levels_tensor, persistent=False)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.long), persistent=False)

    @property
    def dim(self) -> int:
        return len(self.levels_tuple)

    @property
    def codebook_size(self) -> int:
        return math.prod(self.levels_tuple)

    def _view(self, values: Tensor, z: Tensor) -> Tensor:
        if z.ndim == 4:
            return values.view(1, -1, 1, 1)
        return values.view(*([1] * (z.ndim - 1)), -1)

    def bound(self, z: Tensor) -> Tensor:
        levels = self._view(self.levels.to(dtype=z.dtype), z)
        half_l = (levels - 1.0) * (1.0 - self.eps) / 2.0
        offset = torch.where(levels.remainder(2) == 1, 0.0, 0.5)
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        if (z.shape[1] if z.ndim == 4 else z.shape[-1]) != self.dim:
            raise ValueError(f"expected FSQ dimension {self.dim}, got shape {tuple(z.shape)}")
        bounded = self.bound(z)
        rounded = bounded + (bounded.round() - bounded).detach()
        half_width = self._view((self.levels // 2).to(dtype=z.dtype), z)
        quantized = rounded / half_width
        return quantized, self.codes_to_indices(quantized)

    def codes_to_indices(self, quantized: Tensor) -> Tensor:
        if quantized.ndim == 4:
            half_width = (self.levels // 2).to(device=quantized.device).view(1, -1, 1, 1)
            non_centered = (quantized * half_width + half_width).round().long()
            maximum = (self.levels.long() - 1).view(1, -1, 1, 1)
            non_centered = torch.maximum(torch.zeros_like(non_centered), torch.minimum(non_centered, maximum))
            return (non_centered * self.basis.view(1, -1, 1, 1)).sum(dim=1)
        half_width = (self.levels // 2).to(device=quantized.device)
        non_centered = (quantized * half_width + half_width).round().long()
        maximum = self.levels.long() - 1
        non_centered = torch.maximum(torch.zeros_like(non_centered), torch.minimum(non_centered, maximum))
        return (non_centered * self.basis).sum(dim=-1)

    def indices_to_codes(self, indices: Tensor) -> Tensor:
        digits = (indices[..., None] // self.basis) % self.levels.long()
        half_width = self.levels // 2
        return (digits - half_width).to(torch.float32) / half_width


@dataclass(frozen=True)
class FSQAutoencoderConfig:
    image_size: int = 256
    latent_size: int = 4
    base_channels: int = 24
    channel_multipliers: tuple[int, ...] = (1, 1, 2, 2, 4, 4, 4)
    num_res_blocks: int = 1
    levels: tuple[int, ...] = (5, 5, 5, 5, 5, 5)

    @property
    def num_downsamples(self) -> int:
        if self.image_size <= 0 or self.latent_size <= 0:
            raise ValueError("image and latent sizes must be positive")
        if self.image_size % self.latent_size:
            raise ValueError("image size must be divisible by latent size")
        ratio = self.image_size // self.latent_size
        if ratio & (ratio - 1):
            raise ValueError("image-to-latent ratio must be a power of two")
        count = ratio.bit_length() - 1
        maximum = len(self.channel_multipliers) - 1
        if count > maximum:
            raise ValueError(f"architecture supports at most {maximum} downsampling stages")
        return count


class Encoder(nn.Module):
    def __init__(self, config: FSQAutoencoderConfig) -> None:
        super().__init__()
        self.config = config
        channels = config.base_channels
        self.conv_in = nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False)
        self.levels = nn.ModuleList()
        for level_index, multiplier in enumerate(config.channel_multipliers):
            out_channels = config.base_channels * multiplier
            blocks = nn.ModuleList()
            for _ in range(config.num_res_blocks):
                blocks.append(ResBlock(channels, out_channels))
                channels = out_channels
            downsample = Downsample() if level_index < config.num_downsamples else nn.Identity()
            self.levels.append(nn.ModuleDict({"blocks": blocks, "downsample": downsample}))
        self.mid = nn.Sequential(*[ResBlock(channels, channels) for _ in range(config.num_res_blocks)])
        self.norm_out = nn.GroupNorm(_group_count(channels), channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, len(config.levels), kernel_size=1)
        nn.init.normal_(self.conv_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_in(x)
        for level in self.levels:
            for block in level["blocks"]:
                x = block(x)
            x = level["downsample"](x)
        x = self.mid(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class Decoder(nn.Module):
    def __init__(self, config: FSQAutoencoderConfig) -> None:
        super().__init__()
        channels = config.base_channels * config.channel_multipliers[-1]
        self.conv_in = nn.Conv2d(len(config.levels), channels, kernel_size=3, padding=1)
        self.mid = nn.Sequential(*[ResBlock(channels, channels) for _ in range(config.num_res_blocks)])
        self.levels = nn.ModuleList()
        for level_index in reversed(range(len(config.channel_multipliers))):
            out_channels = config.base_channels * config.channel_multipliers[level_index]
            blocks = nn.ModuleList()
            for _ in range(config.num_res_blocks):
                blocks.append(ResBlock(channels, out_channels))
                channels = out_channels
            # Keep the learned convolution at every historical decoder level so
            # changing latent resolution does not change the parameter count.
            upsample = (
                Upsample(channels, scale=level_index <= config.num_downsamples)
                if level_index > 0
                else nn.Identity()
            )
            self.levels.append(nn.ModuleDict({"blocks": blocks, "upsample": upsample}))
        self.norm_out = nn.GroupNorm(_group_count(channels), channels, eps=1e-6)
        self.conv_out = nn.Conv2d(channels, 3, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.mid(self.conv_in(x))
        for level in self.levels:
            for block in level["blocks"]:
                x = block(x)
            x = level["upsample"](x)
        return self.conv_out(F.silu(self.norm_out(x)))


class FSQAutoencoder(nn.Module):
    """RGB image -> spatial FSQ bottleneck -> RGB reconstruction logits."""

    def __init__(self, config: FSQAutoencoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or FSQAutoencoderConfig()
        self.config.num_downsamples  # Validate the requested spatial reduction.
        self.latent_size = self.config.latent_size
        self.encoder = Encoder(self.config)
        self.quantizer = FSQ(self.config.levels)
        self.decoder = Decoder(self.config)

    @property
    def codebook_size(self) -> int:
        return self.quantizer.codebook_size

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        raw = self.encoder(x)
        quantized, indices = self.quantizer(raw)
        return quantized, indices, raw

    def decode(self, quantized: Tensor) -> Tensor:
        return self.decoder(quantized)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        quantized, indices, raw = self.encode(x)
        logits = self.decode(quantized)
        return logits, indices, raw

    def config_dict(self) -> dict[str, object]:
        config = asdict(self.config)
        config["channel_multipliers"] = list(self.config.channel_multipliers)
        config["levels"] = list(self.config.levels)
        config["latent_shape"] = [self.latent_size, self.latent_size, len(self.config.levels)]
        config["codebook_size"] = self.codebook_size
        return config
