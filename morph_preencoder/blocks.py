# Description:
# The blocks in front of the pretrained network, x' = x + sum of s_k * op_k(x). x is one gray channel from 0 to 1, the
# output has three channels (the pretrained network expects them), so every operation has three weights s_k.
# All s_k start at zero = the network starts exactly as without the block.
#   fixed        white top-hats (x - opening), black top-hats (closing - x) with discs 3, 5, 9 and the gradient, only s
#   morph        the same operations, but the structuring elements are learned from this start
#   morph_conv   morph + 8 convolutions 5x5
#   blur_conv    morph_conv + a learned 3x3 smoothing in front of every top-hat (improvement 2, noise raises every maximum)
#   conv         the comparison: only convolutions, the same reach (17 pixels) and at least as many parameters

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SIZES = (3, 5, 9)
NAMES = [f"bílý top-hat {k}" for k in SIZES] + [f"černý top-hat {k}" for k in SIZES] + ["gradient 3"]


def dilate(x: Tensor, w: Tensor) -> Tensor:
    """max over q of x(p - q) + w(q), x [B, 1, H, W], w [k, k]"""
    k = w.shape[-1]
    values = F.unfold(F.pad(x, [k // 2] * 4, value=-1e4), k) + w.flip(0, 1).reshape(1, -1, 1)
    return values.amax(1).view_as(x)


def erode(x: Tensor, w: Tensor) -> Tensor:
    return -dilate(-x, w.flip(0, 1))


def disc(k: int) -> Tensor:
    """0 inside the disc, a low value outside: these pixels do not count, but they can be learned back."""
    axis = torch.arange(k) - k // 2
    inside = axis[:, None] ** 2 + axis[None] ** 2 <= (k / 2) ** 2
    return torch.where(inside, 0.0, -0.3)


class TopHats(nn.Module):
    """[B, 1, H, W] -> [B, 7, H, W], see NAMES. The subtraction from the picture is a part of the operation."""

    def __init__(self, learned: bool, dilate=dilate, blur: bool = False):
        super().__init__()
        self.blur = None
        if blur:  # one smoothing for every operation, it starts as a small Gaussian
            g = torch.tensor([1.0, 2.0, 1.0]) / 4
            self.blur = nn.Conv2d(1, 7, 3, padding=1, padding_mode="replicate", bias=False)
            self.blur.weight = nn.Parameter((g[:, None] * g[None]).expand(7, 1, 3, 3).clone())
        self.white = nn.ParameterList(nn.Parameter(disc(k), learned) for k in SIZES)
        self.black = nn.ParameterList(nn.Parameter(disc(k), learned) for k in SIZES)
        self.edge = nn.Parameter(disc(3), learned)
        self.dilate = dilate

    def erode(self, x: Tensor, w: Tensor) -> Tensor:
        return -self.dilate(-x, w.flip(0, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.blur(x).split(1, 1) if self.blur else [x] * 7
        maps = [v - self.dilate(self.erode(v, w), w) for v, w in zip(x[:3], self.white)]
        maps += [self.erode(self.dilate(v, w), w) - v for v, w in zip(x[3:6], self.black)]
        return torch.cat(maps + [self.dilate(x[6], self.edge) - self.erode(x[6], self.edge)], dim=1)


class PreEncoder(nn.Module):
    def __init__(self, arm: str, dilate=dilate, out: int = 3):
        super().__init__()
        self.arm = arm
        self.tophats = TopHats(arm != "fixed", dilate, arm == "blur_conv") if arm in ("fixed", "morph", "morph_conv", "blur_conv") else None
        self.conv, channels = None, 7 if self.tophats else 0
        if arm in ("morph_conv", "blur_conv"):
            self.conv = nn.Sequential(nn.Conv2d(1, 8, 5, padding=2, padding_mode="replicate"), nn.ReLU())
            channels += 8
        elif arm == "conv":  # 5x5, then 5x5 with holes (dilation=3): reach 17 pixels, as opening with 9x9
            self.conv = nn.Sequential(nn.Conv2d(1, 12, 5, padding=2, padding_mode="replicate"), nn.ReLU(),
                                      nn.Conv2d(12, 12, 5, padding=6, dilation=3, groups=12, padding_mode="replicate"), nn.ReLU())
            channels += 12
        self.s = nn.Parameter(torch.zeros(out, channels))
        self.off = None  # index of an operation which is switched off, only for the interpretation

    def maps(self, x: Tensor) -> Tensor:
        return torch.cat([part(x) for part in (self.tophats, self.conv) if part is not None], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        s = self.s
        if self.off is not None:
            s = s.clone()
            s[:, self.off] = 0
        return x + torch.einsum("ok,bkhw->bohw", s, self.maps(x))


class Shortcut(nn.Module):
    """Improvement 1: the picture and the maps of the block go in the full resolution also around the whole U-Net and are
    added to its answer by two small convolutions. The last one starts at zero."""

    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1 + channels, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 3, padding=1))
        nn.init.zeros_(self.layers[2].weight)
        nn.init.zeros_(self.layers[2].bias)

    def forward(self, x: Tensor, maps: Tensor | None) -> Tensor:
        x = (x - 0.45) / 0.22
        return self.layers(x if maps is None else torch.cat([x, maps * 10], dim=1))
