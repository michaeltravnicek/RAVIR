# The pre-encoder with an auxiliary output (deep supervision): a 1x1 layer on its features gives the map "vessel / not a vessel" with its
# own loss against the mask, and the same map is added to the picture for SLOctolyzer:  x' = x + 0.22 * (last(h) + s * (map - mean)), s from 0.
# The rest of the training is main() of ravir_deep.py, so the only difference from its variants morph4 and conv4 is the auxiliary output.
#   python ravir_aux.py --variant morph4+aux --seed 42 --folder ravir_aux [--save]
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import ravir_deep as r

WEIGHT, SCALE_LR = 0.5, 10  # weight of the auxiliary loss; s learns 10x faster than the other new weights


def vessel_loss(logits: Tensor, mask: Tensor) -> Tensor:
    """Cross entropy + (1 - Dice) of vessels without the class. logits [B, 1, H, W], mask [B, H, W]."""
    y, z = (mask > 0).float(), logits[:, 0].float()
    p = z.sigmoid()
    return F.binary_cross_entropy_with_logits(z, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)


class AuxNetwork(r.Network):
    latest = None  # the auxiliary logits of the last training step, for the loss

    def __init__(self, variant: str):
        super().__init__(variant)
        assert variant.endswith("+aux") and self.pre is not None
        self.pre.aux = nn.Conv2d(self.pre.last.in_channels, 1, 1)
        nn.init.constant_(self.pre.aux.bias, -2.0)  # about 13 % of the pixels are vessels
        self.pre.scale = nn.Parameter(torch.zeros(1))

    def features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        new, h = super().features(x)
        if self.pre is None:  # the finished network without the pre-encoder, for the interpretation
            return new, h
        z = self.pre.aux(h)
        if self.training:
            AuxNetwork.latest = z
        p = z.sigmoid()
        return new + 0.22 * self.pre.scale * (p - p.mean((2, 3), keepdim=True)), h


def groups(modules: nn.Module, lr: float) -> list[dict]:
    out, scale = usual_groups(modules, lr), modules[0].scale
    out[0]["params"] = [p for p in out[0]["params"] if p is not scale]
    return out + [{"params": [scale], "lr": lr * SCALE_LR, "weight_decay": 0.0}]


usual_groups, usual_loss = r.parameter_groups, r.base.make_loss


def make_loss(name: str):
    main = usual_loss(name)
    return lambda logits, mask: main(logits, mask) + WEIGHT * vessel_loss(AuxNetwork.latest, mask)


if __name__ == "__main__":
    r.Network, r.parameter_groups, r.base.make_loss = AuxNetwork, groups, make_loss
    r.main()
