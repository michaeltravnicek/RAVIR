# Description:
# The smallest network which can choose between morphology and convolution. Two identical layers, each of them:
#
#              +-- erosion  (learned 5x5 element) --+
#   image -----+-- dilation (learned 5x5 element) --+-- Squeeze and Excitation -- sum of the three -- output
#              +-- convolution (learned 5x5) -------+   (one weight 0..1 per branch)
#
# Nothing says which operation belongs where. Opening = erosion then dilation, closing = dilation then erosion, and an
# ordinary CNN = convolution, ReLU, convolution, so the same network can become any of them, depending on the data.

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BRANCHES = ("erosion", "dilation", "convolution")


def dilate(x: Tensor, w: Tensor) -> Tensor:
    """(x + w)(p) = max over q of x(p - q) + w(q), x is [B, 1, H, W], w is [K, K]."""
    k = w.shape[-1]
    windows = F.unfold(F.pad(x, [k // 2] * 4, value=-1e4), k)  # [B, K * K, H * W], outside the image never wins
    return (windows + w.flip(0, 1).reshape(1, -1, 1)).amax(1).view_as(x)


def erode(x: Tensor, w: Tensor) -> Tensor:
    """(x - w)(p) = min over q of x(p + q) - w(q)."""
    return -dilate(-x, w.flip(0, 1))


class SqueezeExcitation(nn.Module):
    """Hu et al. 2018: average of every channel -> two small linear layers -> one weight 0..1 per channel.
    Options which are not in the original:
      normalized  the averages are first shifted and scaled over the pictures (batch normalization without weights).
                  Averages of two pictures differ only by about 0.1, so without it the layers hardly notice them.
      softmax     normalized, and the weights have the sum 1, so the branches compete (Selective Kernel networks)"""

    def __init__(self, channels: int, hidden: int = 8, kind: str = "original"):
        super().__init__()
        self.normalize = nn.Identity() if kind == "original" else nn.BatchNorm1d(channels, affine=False)
        self.layers = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels),
                                    nn.Softmax(dim=1) if kind == "softmax" else nn.Sigmoid())

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(self.normalize(x.mean((2, 3))))  # [B, C]


class InceptionLayer(nn.Module):
    def __init__(self, k: int = 5, se: str = "original"):
        super().__init__()
        # 0 = the pixel belongs to the element, a very negative value = it does not. It starts as a nearly full square
        # and the training removes pixels. From random values it often ended with a shifted, cut off element, because
        # opening and closing are the same for a shifted element.
        self.erosion = nn.Parameter(-0.05 * torch.rand(k, k))
        self.dilation = nn.Parameter(-0.05 * torch.rand(k, k))
        self.convolution = nn.Conv2d(1, 1, k, padding=k // 2, padding_mode="replicate")
        self.se = SqueezeExcitation(len(BRANCHES), kind=se)

    def forward(self, x: Tensor, off: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Returns the output, the three branches after weighting and the weights. `off` disables one branch."""
        branches = torch.cat([erode(x, self.erosion), dilate(x, self.dilation), self.convolution(x)], dim=1)
        weights = self.se(branches)
        if off is not None:
            weights = weights * (torch.arange(len(BRANCHES), device=x.device) != off)
        weighted = branches * weights[:, :, None, None]
        return weighted.sum(1, keepdim=True), weighted, weights


class MorphInception(nn.Module):
    def __init__(self, se: str = "original"):
        super().__init__()
        self.first, self.second = InceptionLayer(se=se), InceptionLayer(se=se)

    def forward(self, x: Tensor) -> Tensor:
        return self.second(F.relu(self.first(x)[0]))[0]


class PlainCNN(nn.Module):
    """The comparison: an ordinary CNN with two layers and about the same number of parameters."""

    def __init__(self, channels: int = 5, k: int = 5):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1, channels, k, padding=k // 2, padding_mode="replicate"), nn.ReLU(),
                                    nn.Conv2d(channels, 1, k, padding=k // 2, padding_mode="replicate"))

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)
