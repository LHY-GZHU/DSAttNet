from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .evidence import EvidenceBranch, Opinion


def pixel_norm(x: Tensor) -> Tensor:
    return x * (x.square().mean(dim=1, keepdim=True) + 1e-8).rsqrt()


class EqualizedConv(nn.Module):
    def __init__(self, source: int, target: int, kernel: int = 3, *, padding: int = 1, gain: float = 2.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(target, source, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(target))
        self.scale = sqrt(gain / (source * kernel * kernel))
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, self.weight * self.scale, self.bias, padding=self.padding)


class GeneratorBlock(nn.Module):
    def __init__(self, source: int, target: int):
        super().__init__()
        self.first = EqualizedConv(source, target)
        self.second = EqualizedConv(target, target)

    def forward(self, x: Tensor) -> Tensor:
        x = pixel_norm(F.leaky_relu(self.first(x), 0.2))
        return pixel_norm(F.leaky_relu(self.second(x), 0.2))


class ProgressiveGenerator(nn.Module):
    """Progressive synthesis with RGB fade-in at every new resolution."""

    def __init__(self, latent_dim: int, channels: tuple[int, ...]):
        super().__init__()
        self.channels = channels
        self.initial_weight = nn.Parameter(torch.randn(channels[0] * 16, latent_dim))
        self.initial_bias = nn.Parameter(torch.zeros(channels[0] * 16))
        self.initial_scale = sqrt(2.0 / latent_dim)
        self.initial_conv = EqualizedConv(channels[0], channels[0])
        self.blocks = nn.ModuleList(GeneratorBlock(a, b) for a, b in zip(channels, channels[1:]))
        self.to_rgb = nn.ModuleList(EqualizedConv(c, 3, 1, padding=0, gain=1.0) for c in channels)

    def forward(self, noise: Tensor, stage: int, fade: float = 1.0) -> Tensor:
        x = F.linear(pixel_norm(noise), self.initial_weight * self.initial_scale, self.initial_bias)
        x = pixel_norm(F.leaky_relu(x.reshape(-1, self.channels[0], 4, 4), 0.2))
        x = pixel_norm(F.leaky_relu(self.initial_conv(x), 0.2))
        for index in range(stage):
            upsampled = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.blocks[index](upsampled)
            if index + 1 == stage and fade < 1.0:
                previous = self.to_rgb[stage - 1](upsampled)
                return torch.lerp(previous, self.to_rgb[stage](x), fade).tanh()
        return self.to_rgb[stage](x).tanh()


@dataclass
class CriticOutput:
    score: Tensor
    opinions: tuple[Opinion, ...]


class ProgressiveCritic(nn.Module):
    """Scalar WGAN-GP critic with optional binary evidence at each active resolution."""

    def __init__(self, channels: tuple[int, ...], evidential: bool = True):
        super().__init__()
        self.from_rgb = nn.ModuleList(EqualizedConv(3, c, 1, padding=0) for c in channels)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                EqualizedConv(high, high),
                nn.LeakyReLU(0.2),
                EqualizedConv(high, low),
                nn.LeakyReLU(0.2),
                nn.AvgPool2d(2),
            )
            for low, high in zip(channels, channels[1:])
        )
        initial = channels[0]
        self.final = nn.Sequential(
            EqualizedConv(initial + 1, initial),
            nn.LeakyReLU(0.2),
            EqualizedConv(initial, initial, 4, padding=0),
            nn.LeakyReLU(0.2),
            EqualizedConv(initial, 1, 1, padding=0, gain=1.0),
        )
        self.evidence = nn.ModuleList(
            EvidenceBranch(c, 2, (256, 128, 64)) for c in channels
        ) if evidential else None

    def forward(self, images: Tensor, stage: int, fade: float = 1.0, *, with_evidence: bool = True) -> CriticOutput:
        opinions = []
        branches = self.evidence if with_evidence else None
        x = F.leaky_relu(self.from_rgb[stage](images), 0.2)
        for level in range(stage, -1, -1):
            if branches is not None:
                opinions.append(branches[level](x))
            if level == 0:
                break
            x = self.blocks[level - 1](x)
            if level == stage and fade < 1.0:
                old_rgb = self.from_rgb[level - 1](F.avg_pool2d(images, 2))
                x = torch.lerp(F.leaky_relu(old_rgb, 0.2), x, fade)
        std = (x.var(dim=0, unbiased=False) + 1e-8).sqrt().mean()
        std_feature = std.expand(x.shape[0], 1, x.shape[2], x.shape[3])
        score = self.final(torch.cat((x, std_feature), dim=1)).flatten()
        return CriticOutput(score, tuple(opinions))


def wasserstein_gradient_penalty(
    critic: ProgressiveCritic, real: Tensor, fake: Tensor, stage: int, fade: float,
) -> Tensor:
    mix = torch.rand((real.shape[0], 1, 1, 1), device=real.device, dtype=real.dtype)
    interpolated = torch.lerp(real, fake, mix).requires_grad_(True)
    scores = critic(interpolated, stage, fade, with_evidence=False).score
    gradient, = torch.autograd.grad(scores.sum(), interpolated, create_graph=True)
    return (gradient.flatten(1).norm(dim=1) - 1.0).square().mean()
