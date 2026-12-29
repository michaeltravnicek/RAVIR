# Two changes of the auxiliary output on RAVIR (ravir_aux.py), alone and together:
#   +thin   the auxiliary loss weights every vessel pixel by 1 / width of the vessel (mean weight of vessels 1), so thin vessels count more
#   +hint   teacher forcing: SLOctolyzer gets a * mask + (1 - a) * map in place of the map, a falls from 1 to 0 in the first 70 % of the
#           training; 20 % of the squares 32 x 32 are missing in the mask, so that it does not get used to a perfect one.
#           The pre-encoder never sees the mask, it learns its map all the time from its own loss.
#   python ravir_hint.py --variant morph4+aux+thin+hint --seed 42 --folder ravir_hint
# Afterwards the finished network answers also without the map (s = 0): <name>_nomap.npz
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from torch import Tensor, nn

import ravir_aux as a
import ravir_deep as r

HELD, STEPS, FADE, SQUARE, MISSING = {0, 1, 5, 8}, 14 * 30, 0.7, 32, 0.2


def thin_weight(mask: np.ndarray) -> np.ndarray:
    """1 / width of the vessel at the nearest point of its centre line, mean 1 over the vessels, 1 in the background."""
    vessel = mask > 0
    if not vessel.any():
        return np.ones(mask.shape, np.float32)
    line = skeletonize(vessel)
    y, x = distance_transform_edt(~line, return_distances=False, return_indices=True)
    w = 1 / np.clip(2 * distance_transform_edt(vessel)[y, x], 2, 30)
    return np.where(vessel, w / w[vessel].mean(), 1).astype(np.float32)


class WithMask(r.WithMaps):
    """Only for the training pictures the mask and the weights are added as two more channels, the held-out ones have only the picture."""

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        gray, mask = super().__getitem__(i)
        if HELD & set(self.ids):
            return gray, mask
        m = np.asarray(mask)
        return torch.cat([gray, torch.from_numpy(np.stack([(m > 0).astype(np.float32), thin_weight(m)]))]), mask


class HintNetwork(a.AuxNetwork):
    current = weight = None

    def __init__(self, variant: str):
        super().__init__(variant.split("+")[0] + "+aux")
        self.hint, self.thin, self.step, self.mask = "hint" in variant, "thin" in variant, 0, None
        self.random = None  # its own random numbers, the order of pictures and the augmentations stay as in the other variants
        HintNetwork.current, self.steps = self, STEPS

    def share(self) -> float:
        return max(0.0, 1 - self.step / (FADE * self.steps)) if self.hint and self.training else 0.0

    def features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if self.pre is None:
            return super().features(x)
        new, h = r.Network.features(self, x)
        z = self.pre.aux(h)
        p, share = z.sigmoid(), self.share()
        if self.training:
            a.AuxNetwork.latest = z
        if share:
            if self.random is None:
                self.random = torch.Generator(x.device).manual_seed(r.base.training.SEED)
            n = -(-x.shape[-1] // SQUARE)
            keep = (torch.rand(len(x), 1, n, n, generator=self.random, device=x.device) > MISSING).float()
            keep = F.interpolate(keep, scale_factor=SQUARE, mode="nearest")[..., :x.shape[-2], :x.shape[-1]]
            p = share * self.mask * keep + (1 - share) * p
        return new + 0.22 * self.pre.scale * (p - p.mean((2, 3), keepdim=True)), h

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            self.mask, HintNetwork.weight = x[:, 1:2], x[:, 2]
        out = super().forward(x[:, :1])
        self.step += self.training
        return out


def vessel_loss(logits: Tensor, mask: Tensor, w: Tensor) -> Tensor:
    y, z = (mask > 0).float(), logits[:, 0].float()
    p = z.sigmoid()
    return (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).mean() + 1 - (2 * (w * p * y).sum() + 1) / ((w * p).sum() + (w * y).sum() + 1)


def make_loss(name: str):
    main = a.usual_loss(name)

    def loss(logits: Tensor, mask: Tensor) -> Tensor:
        w = HintNetwork.weight if HintNetwork.current.thin else torch.ones_like(HintNetwork.weight)
        region = getattr(HintNetwork.current, "region", None)  # +band of ravir_small.py: the map learns the band around the vessels
        return main(logits, mask) + a.WEIGHT * vessel_loss(a.AuxNetwork.latest, mask if region is None else region, w)
    return loss


if __name__ == "__main__":
    r.Network, r.parameter_groups, r.base.make_loss, r.WithMaps = HintNetwork, a.groups, make_loss, WithMask
    r.main()
    parser = argparse.ArgumentParser()
    for n in ("--variant", "--seed", "--folder"):
        parser.add_argument(n)
    args = parser.parse_known_args()[0]
    net = HintNetwork.current.eval()
    s = float(net.pre.scale)
    net.pre.scale.data.zero_()
    config = r.base.TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
    held = WithMask(r.base.SampleDataset(r.base.DATA, 768, r.base.val_transform(config)), sorted(HELD), False)
    p = np.stack([r.base.predict(net, held[i][0][None].cuda(), (768, 768))[1] for i in range(4)])
    np.savez(r.HERE / "results" / args.folder / f"{args.variant}_{args.seed}_nomap.npz", index=sorted(HELD), prob=p.astype(np.float16))
    print("s", s, "steps", net.step)
