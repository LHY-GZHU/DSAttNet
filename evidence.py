from dataclasses import dataclass
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.distributions import Dirichlet, kl_divergence
from torch.nn import functional as F


class DWAM(nn.Module):
    """Channel and spatial reweighting in Eqs. (1) through (3)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.descriptor_projection = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU())
        self.channel_attention = nn.Sequential(
            nn.Conv2d(3 * channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
        self.local = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.strip7 = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels),
            nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels),
        )
        self.strip11 = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 11), padding=(0, 5), groups=channels),
            nn.Conv2d(channels, channels, (11, 1), padding=(5, 0), groups=channels),
        )
        self.spatial_projection = nn.Conv2d(channels, channels, 1)

    def forward(self, feature: Tensor) -> Tensor:
        values = self.descriptor_projection(feature).flatten(2)
        descriptors = torch.cat(
            (values.mean(dim=2), values.amax(dim=2), values.median(dim=2).values), dim=1,
        )
        channel_feature = feature * self.channel_attention(descriptors[:, :, None, None])
        local = self.local(channel_feature)
        spatial = self.spatial_projection(local + self.strip7(local) + self.strip11(local))
        return channel_feature * spatial


@dataclass
class Opinion:
    alpha: Tensor
    belief: Tensor
    uncertainty: Tensor
    probabilities: Tensor


def dirichlet_opinion(alpha: Tensor) -> Opinion:
    """Form an opinion using Eqs. (4), (5) and (10)."""
    strength = alpha.sum(dim=1, keepdim=True)
    return Opinion(
        alpha=alpha,
        belief=(alpha - 1.0) / strength,
        uncertainty=alpha.shape[1] / strength,
        probabilities=alpha / strength,
    )


class EvidenceBranch(nn.Module):
    def __init__(self, channels: int, classes: int, hidden: tuple[int, ...] = ()):
        super().__init__()
        self.attention = DWAM(channels)
        layers: list[nn.Module] = []
        width = channels
        for next_width in hidden:
            layers.extend((nn.Linear(width, next_width), nn.ReLU(), nn.Dropout(0.1)))
            width = next_width
        layers.extend((nn.Linear(width, classes), nn.Softplus()))
        self.collector = nn.Sequential(*layers)

    def forward(self, feature: Tensor) -> Opinion:
        pooled = self.attention(feature).mean(dim=(2, 3))
        evidence = self.collector(pooled).float()
        return dirichlet_opinion(evidence + 1.0)


def aggregate_opinions(opinions: tuple[Opinion, ...]) -> Opinion:
    """Apply the archived ConvNeXt fusion rule in shallow-to-deep order."""
    alpha = opinions[0].alpha
    for opinion in opinions[1:]:
        alpha = (alpha + opinion.alpha) / 2.0
    return dirichlet_opinion(alpha)


def cross_scale_consistency(opinions: tuple[Opinion, ...], *, classifier: bool = False) -> Tensor:
    if len(opinions) == 1:
        return opinions[0].alpha.new_zeros(())
    terms = []
    for left, right in combinations(opinions, 2):
        distance = (left.probabilities - right.probabilities).abs().sum(dim=1, keepdim=True) / 2.0
        weight = (1.0 - left.uncertainty) * (1.0 - right.uncertainty)
        terms.append((distance * weight).mean())
    pair_mean = torch.stack(terms).mean()
    # Eq. (7) averages over pairs. Eq. (13) divides the ordered sum by N-1.
    return pair_mean * len(opinions) if classifier else pair_mean


def evidential_cross_entropy(alpha: Tensor, labels: Tensor, kl_weight: float) -> Tensor:
    target = F.one_hot(labels, num_classes=alpha.shape[1]).to(alpha.dtype)
    expected = torch.digamma(alpha.sum(dim=1, keepdim=True)) - torch.digamma(alpha)
    fitting = (target * expected).sum(dim=1)
    adjusted = 1.0 + (1.0 - target) * (alpha - 1.0)
    prior = torch.ones_like(adjusted)
    regularization = kl_divergence(
        Dirichlet(adjusted, validate_args=False),
        Dirichlet(prior, validate_args=False),
    )
    return (fitting + kl_weight * regularization).mean()
