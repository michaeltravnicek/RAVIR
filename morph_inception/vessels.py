# Description:
# A task closer to the real one: dark curved vessels of different width, dark dots, noise and an uneven background. The
# network returns the mask of the vessels, so the right answer is not made by morphology. Trained with many or with few
# pictures.
#   choice   two blocks from morph_network.py (erosion, dilation, convolution, choice in every pixel)
#   gated    the same with convolutions only
#   lines    like gated, but the network also gets the picture closed and opened by lines in 12 directions (Zana and Klein
#            2001, Sazak et al. 2018), only long dark or bright structures are left
#   copies   the comparison for lines: copies of the picture instead of them, the same number of parameters
#   plain    ordinary CNN with two layers and about the same number of parameters
#
# Usage:
#   python vessels.py choice --pictures 16 --seed 0

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from morph_network import ChoiceBlock

from network import PlainCNN

SIZE = 64
RESULTS = Path(__file__).parent / "results" / "vessels"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def picture(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for _ in range(rng.integers(2, 5)):
        angle, bend = rng.uniform(0, 2 * np.pi), rng.uniform(-0.03, 0.03)
        steps = angle + bend * np.arange(120) + 0.15 * np.sin(np.arange(120) * rng.uniform(0.05, 0.2))
        points = rng.uniform(0, SIZE, 2) + np.cumsum(np.stack([np.cos(steps), np.sin(steps)], 1), 0)
        cv2.polylines(mask, [points.round().astype(np.int32)], False, 1, int(rng.choice([1, 1, 2, 3, 5])))
    dark = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.7) * rng.uniform(0.12, 0.35)
    for x, y in rng.integers(0, SIZE - 4, (rng.integers(15, 30), 2)):  # dots as dark as the vessels
        w, h = rng.integers(1, 5, 2)
        dark[y:y + h, x:x + w] = np.maximum(dark[y:y + h, x:x + w], rng.uniform(0.12, 0.35) * (1 - mask[y:y + h, x:x + w]))
    background = cv2.resize(rng.uniform(0.45, 0.75, (4, 4)).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return (background - dark + rng.normal(0, 0.05, dark.shape)).astype(np.float32), mask.astype(np.float32)


def batch(n: int, seed: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    pairs = [picture(rng) for _ in range(n)]
    return tuple(torch.from_numpy(np.stack(part))[:, None] for part in zip(*pairs))


def line(length: int, angle: float) -> np.ndarray:
    element, c = np.zeros((length, length), np.uint8), length // 2
    t = np.linspace(-c, c, 4 * length)
    element[(c + t * np.sin(angle)).round().astype(int), (c + t * np.cos(angle)).round().astype(int)] = 1
    return element


def line_filters(x: Tensor) -> Tensor:
    """[N, 1, H, W] -> [N, 5, H, W]: the picture, its closings (the darkest of 12 directions) and openings (the brightest)
    by lines with 7 and 13 pixels."""
    rows = []
    for image in x[:, 0].numpy():
        row = [image]
        for length in (7, 13):
            elements = [line(length, a) for a in np.arange(12) * np.pi / 12]
            row.append(np.min([cv2.morphologyEx(image, cv2.MORPH_CLOSE, e) for e in elements], axis=0))
            row.append(np.max([cv2.morphologyEx(image, cv2.MORPH_OPEN, e) for e in elements], axis=0))
        rows.append(np.stack(row))
    return torch.from_numpy(np.stack(rows))


def make(variant: str) -> nn.Module:
    if variant == "plain":
        return PlainCNN(224)
    inputs = 5 if variant in ("lines", "copies") else 1
    first, second = (ChoiceBlock(c, 16, morphological=variant == "choice") for c in (inputs, 16))
    return nn.Sequential(first, nn.ReLU(), second, nn.Conv2d(16, 1, 1))


def prepare(x: Tensor, variant: str) -> Tensor:
    return line_filters(x) if variant == "lines" else x.repeat(1, 5, 1, 1) if variant == "copies" else x


def flips(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Random flips and quarter turns of the whole batch, so that few pictures are not simply remembered."""
    k, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
    x, y = x.rot90(k, (2, 3)), y.rot90(k, (2, 3))
    return (x.flip(3), y.flip(3)) if flip else (x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["choice", "gated", "lines", "copies", "plain"])
    parser.add_argument("--pictures", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()

    torch.set_num_threads(2)
    x, y = batch(args.pictures, args.seed)
    test_x, test_y = batch(128, 10_000)
    torch.manual_seed(args.seed)
    network = make(args.variant).to(DEVICE)
    x, y, test = prepare(x, args.variant).to(DEVICE), y.to(DEVICE), prepare(test_x, args.variant).to(DEVICE)
    optimizer = torch.optim.Adam(network.parameters(), 0.01 if args.variant != "plain" else 0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    for step in range(args.steps):
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        images, masks = flips(x[index], y[index])
        loss = F.binary_cross_entropy_with_logits(network(images), masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    network.eval()
    with torch.no_grad():
        output = network(test).sigmoid().cpu()
        train_output = network(x[:128]).sigmoid()
    dice = lambda p, t: (2 * ((p > 0.5) * t).sum() / ((p > 0.5).sum() + t.sum())).item()
    result = {"variant": args.variant, "pictures": args.pictures, "seed": args.seed, "dice": dice(output, test_y),
              "train_dice": dice(train_output, y[:128]), "parameters": sum(p.numel() for p in network.parameters())}
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"{args.variant}_{args.pictures}_{args.seed}"
    (RESULTS / f"{name}.json").write_text(json.dumps(result) + "\n")
    np.savez_compressed(RESULTS / f"{name}.npz", input=test_x[:6, 0], answer=test_y[:6, 0], output=output[:6, 0])
    print(json.dumps(result))
