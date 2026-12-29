# Description:
# The second task close to the real one: every vessel is an artery or a vein, but the class can be recognized only at its
# beginning, as near the optic disc. The network has to carry it along the whole vessel, also over crossings.
#   geo_morph   small CNN + repeated dilation limited by the vessel (morphological reconstruction), research/finetune.py
#   geo_limited the same, but the price of a step cannot be positive (without it most of the runs learned nothing)
#   geo_marker  as in the definition of morphological reconstruction: the CNN says separately where the spreading begins
#               (markers of arteries and veins) and where it may go (vessels), the class comes only from the spread markers
#   conv_marker the same with a weighted average instead of the maximum
#   unet_marker geo_marker with the small U-Net instead of the small CNN
#   geo_conv    the same with a weighted average instead of the maximum
#   lift_morph  geo_limited in 12 separate layers, one for every direction of a vessel, so that the class should not leak
#               into the other vessel at a crossing (idea: Smets et al., PDE-based Group Equivariant CNNs, arXiv 2001.09046)
#   lift_conv   the same with a weighted average
#   local       only the small CNN, it sees 17 pixels
#   unet        small U-Net without morphology, it sees the whole picture, about the same number of parameters
#   unet_large  U-Net with 5 times more parameters
#
# Usage:
#   python spreading.py geo_morph --pictures 16 --seed 0

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
from finetune import GeodesicSpreading
from morph_network import _Dilation

SIZE = 64
RESULTS = Path(__file__).parent / "results" / "spreading"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def picture(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """[2, H, W] noisy vessels and noisy evidence of the class at their beginnings, mask 0 / 1 artery / 2 vein."""
    mask, evidence = np.zeros((SIZE, SIZE), np.uint8), np.zeros((SIZE, SIZE), np.float32)
    for _ in range(rng.integers(3, 6)):
        label = int(rng.integers(1, 3))
        y, angle, n = rng.uniform(4, SIZE - 4), rng.uniform(-0.6, 0.6), 80
        steps = angle + rng.uniform(-0.02, 0.02) * np.arange(n) + 0.2 * np.sin(np.arange(n) * rng.uniform(0.05, 0.2))
        points = (np.array([0, y]) + np.cumsum(np.stack([np.cos(steps), np.sin(steps)], 1), 0)).round().astype(np.int32)
        width = int(rng.choice([1, 2, 3, 3]))
        cv2.polylines(mask, [points], False, label, width)
        cv2.polylines(evidence, [points[:7]], False, 1.0 if label == 1 else -1.0, width)
    vessels = cv2.GaussianBlur((mask > 0).astype(np.float32), (3, 3), 0.6) + rng.normal(0, 0.15, mask.shape)
    evidence = evidence + rng.normal(0, 0.3, mask.shape)
    return np.stack([vessels, evidence]).astype(np.float32), mask.astype(np.int64)


def batch(n: int, seed: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    return tuple(torch.from_numpy(np.stack(part)) for part in zip(*(picture(rng) for _ in range(n))))


def convolutions(*channels: int) -> nn.Sequential:
    layers = []
    for a, b in zip(channels, channels[1:]):
        layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*layers)


class SmallUNet(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.down = nn.ModuleList([convolutions(2, c, c), convolutions(c, c, c), convolutions(c, c, c), convolutions(c, c, c),
                                   convolutions(c, c, c)])
        self.up = nn.ModuleList([convolutions(2 * c, c) for _ in range(4)])
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x: Tensor) -> Tensor:
        features = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            features.append(x)
        for block, skip in zip(self.up, features[-2::-1]):
            x = block(torch.cat([F.interpolate(x, scale_factor=2), skip], 1))
        return self.out(x)


class Spreading(nn.Module):
    """Small CNN and then the spreading of the class. Its gain starts at zero in finetune.py because the network there is
    already trained, here at 0.3 so that it learns from the beginning."""

    def __init__(self, morphological: bool | None, c: int = 11, steps: int = 80, limited: bool = False):
        super().__init__()
        self.cnn = nn.Sequential(convolutions(2, *[c] * 8), nn.Conv2d(c, 3, 1))
        self.geo = None if morphological is None else GeodesicSpreading(morphological, steps, limited)
        if self.geo is not None:
            nn.init.constant_(self.geo.gain, 0.3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.cnn(x)
        return x if self.geo is None else self.geo(x)


class MarkerSpreading(nn.Module):
    def __init__(self, morphological: bool, unet: bool = False, c: int = 11, steps: int = 80):
        super().__init__()
        # three outputs: vessel, artery marker, vein marker
        self.cnn = SmallUNet(8) if unet else nn.Sequential(convolutions(2, *[c] * 8), nn.Conv2d(c, 3, 1))
        self.geo = GeodesicSpreading(morphological, steps, limited=morphological)
        self.sharpness = nn.Parameter(torch.tensor(5.0))
        self.geo.gain.requires_grad_(False)  # replaced by the sharpness

    def markers(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.cnn(x)
        return x[:, :1], (x[:, 1:] - 2).sigmoid()  # at the beginning there are nearly no markers

    def forward(self, x: Tensor) -> Tensor:
        vessel, markers = self.markers(x)
        m = self.geo.spread(markers, vessel.sigmoid())
        difference = self.sharpness * (m[:, :1] - m[:, 1:])
        return torch.cat([torch.zeros_like(vessel), vessel + difference, vessel - difference], 1)


class LiftedSpreading(nn.Module):
    """The network also says in which directions the vessel goes at every pixel, at a crossing there can be two. The class
    spreads separately in every direction, only along it, and for a price into the neighbouring direction."""

    def __init__(self, morphological: bool, c: int = 11, steps: int = 80, directions: int = 12):
        super().__init__()
        self.morphological, self.steps, self.k = morphological, steps, directions
        self.cnn = nn.Sequential(convolutions(2, *[c] * 8), nn.Conv2d(c, 3 + directions, 1))
        y, x = torch.meshgrid(torch.arange(3) - 1, torch.arange(3) - 1, indexing="ij")
        angle = torch.arange(directions).view(-1, 1, 1) * torch.pi / directions
        distance = (x ** 2 + y ** 2).float().sqrt()
        along = (x * angle.cos() + y * angle.sin()).abs() / distance.clamp(min=1)
        price = torch.where((along > 0.85) | (distance == 0), 0.01 * distance, torch.tensor(1.0))
        self.price = nn.Parameter(price if morphological else 4 * price)
        self.turn = nn.Parameter(torch.tensor(0.05 if morphological else 1.0))
        self.gain = nn.Parameter(torch.tensor(0.3))
        self.register_buffer("moves", (distance > 0).float())

    def forward(self, x: Tensor) -> Tensor:
        out = self.cnn(x)
        logits, p = out[:, :3], out[:, :3].softmax(1)
        n, _, h, w = logits.shape
        paths = torch.minimum(1 - p[:, :1], (out[:, 3:] + 1).sigmoid())
        self.paths = paths.detach()
        difference = p[:, 1:2] - p[:, 2:3]
        paths = torch.cat([paths, paths], 1)
        m = torch.minimum(torch.cat([difference, -difference], 1).clamp(min=0).repeat_interleave(self.k, 1), paths)
        price, turn = -(self.price.abs() * self.moves).repeat(2, 1, 1), self.turn.abs()

        def neighbours(z: Tensor) -> tuple[Tensor, Tensor]:
            z = z.view(n, 2, self.k, h, w)
            return z.roll(1, 2).flatten(1, 2), z.roll(-1, 2).flatten(1, 2)

        if self.morphological:
            for _ in range(self.steps):
                spread = _Dilation.apply(m, price)
                m = torch.minimum(torch.maximum(spread, torch.maximum(*neighbours(m)) - turn), paths)
        else:
            g = price.flatten(1).softmax(1).view(-1, 1, 3, 3)
            mix = lambda z: F.conv2d(z, g, padding=1, groups=2 * self.k) + (-turn).exp() * sum(neighbours(z)) / 9
            weight = (paths / (mix(paths) + 1e-3)).clamp(max=1)
            for _ in range(self.steps):
                m = weight * mix(m)
        m = m.view(n, 2, self.k, h, w).amax(2)
        change = 20 * self.gain * (m[:, :1] - m[:, 1:])
        return logits + torch.cat([torch.zeros_like(change), change, -change], 1)


def make(variant: str) -> nn.Module:
    if variant.startswith("lift"):
        return LiftedSpreading(variant == "lift_morph")
    if variant.endswith("_marker"):
        return MarkerSpreading(variant != "conv_marker", unet=variant == "unet_marker")
    if variant.startswith("unet"):
        return SmallUNet(8 if variant == "unet" else 18)
    return Spreading({"geo_morph": True, "geo_limited": True, "geo_conv": False, "local": None}[variant],
                     limited=variant == "geo_limited")


def scores(output: Tensor, y: Tensor) -> dict[str, float]:
    p = output.argmax(1)
    dice = [(2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum())).item() for c in (1, 2)]
    found = (p > 0) & (y > 0)
    return {"dice": sum(dice) / 2, "swapped": ((p != y) & found).sum().item() / max(1, found.sum().item()),
            "vessels": (2 * found.sum() / ((p > 0).sum() + (y > 0).sum())).item()}


def train(variant: str, pictures: int, seed: int, steps: int = 2000) -> nn.Module:
    x, y = (part.to(DEVICE) for part in batch(pictures, seed))
    torch.manual_seed(seed)
    network = make(variant).to(DEVICE)
    optimizer = torch.optim.Adam([p for p in network.parameters() if p.requires_grad], 0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        images, masks = x[index], y[index]
        if torch.randint(2, ()):  # upside down, and in half of the steps arteries and veins exchange their roles
            images, masks = images.flip(2), masks.flip(1)
        if torch.randint(2, ()):
            images, masks = images * images.new_tensor([1, -1])[:, None, None], (3 - masks) * (masks > 0)
        loss = F.cross_entropy(network(images), masks, weight=images.new_tensor([1.0, 3.0, 3.0]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return network.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["geo_morph", "geo_limited", "geo_marker", "conv_marker", "unet_marker", "geo_conv", "local", "unet", "unet_large",
                                            "lift_morph", "lift_conv"])
    parser.add_argument("--pictures", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()

    torch.set_num_threads(2)
    start = time.time()
    network = train(args.variant, args.pictures, args.seed, args.steps)
    x, y = batch(args.pictures, args.seed)
    test_x, test_y = batch(128, 10_000)
    with torch.no_grad():
        output = torch.cat([network(part.to(DEVICE)).cpu() for part in test_x.split(16)])
        train_output = torch.cat([network(part.to(DEVICE)).cpu() for part in x[:128].split(16)])
    result = {"variant": args.variant, "pictures": args.pictures, "seed": args.seed, **scores(output, test_y),
              "train_dice": scores(train_output, y[:128])["dice"], "parameters": sum(p.numel() for p in network.parameters()),
              "seconds": round(time.time() - start)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"{args.variant}_{args.pictures}_{args.seed}"
    (RESULTS / f"{name}.json").write_text(json.dumps(result) + "\n")
    np.savez_compressed(RESULTS / f"{name}.npz", input=test_x[:6], answer=test_y[:6], output=output[:6].argmax(1))
    print(json.dumps(result))
