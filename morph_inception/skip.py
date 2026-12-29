# Description:
# Two questions about networks from morphological operations:
# 1. Can they learn a top-hat with a skip connection? Black top-hat = closing - picture, white top-hat = picture - opening.
#    Two layers with only erosion and dilation (ideas.py) and at the end
#      none     F(x)
#      resnet   F(x) + x, as in ResNet
#      minus    F(x) - x
#      learned  a * F(x) + b * x, both start at 1 as in ResNet, so the network has to find the sign itself
#      sign     s * (F(x) - x), one learned number which starts at 0: positive is black top-hat, negative white
# 2. Can h in the h-maxima transform be learned? It cuts maxima lower than h: reconstruction of x from the marker x - h.
#
# Usage:
#   python skip.py                  everything, 2 minutes
#   python skip.py black sign       one task and one skip

import sys

import numpy as np
import torch
from skimage.morphology import reconstruction
from torch import Tensor, nn

from data import closing, opening, picture
from ideas import DEVICE, ChoiceNetwork, error
from network import dilate

TASKS = {"black top-hat": lambda image: closing(image) - image, "white top-hat": lambda image: image - opening(image)}
SKIPS = {"none": (1.0, 0.0), "resnet": (1.0, 1.0), "minus": (1.0, -1.0), "learned": (1.0, 1.0), "sign": (0.0, 0.0)}
TRUE_H = 0.25


class SkipNetwork(nn.Module):
    def __init__(self, skip: str):
        super().__init__()
        self.layers = ChoiceNetwork(convolution=False)
        self.ab = nn.Parameter(torch.tensor(SKIPS[skip]), requires_grad=skip == "learned")
        self.s = nn.Parameter(torch.tensor(0.0)) if skip == "sign" else None

    def forward(self, x: Tensor) -> Tensor:
        if self.s is not None:
            return self.s * (self.layers(x) - x)
        return self.ab[0] * self.layers(x) + self.ab[1] * x


class HMaxima(nn.Module):
    def __init__(self, h: float = 0.05, steps: int = 40):
        super().__init__()
        self.h, self.steps = nn.Parameter(torch.tensor(h)), steps

    def forward(self, x: Tensor) -> Tensor:
        marker, flat = x - self.h.abs(), x.new_zeros(3, 3)
        for _ in range(self.steps):
            marker = torch.minimum(dilate(marker, flat), x)
        return marker


def data(function, n: int, seed: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    images = [picture(rng) for _ in range(n)]
    return tuple(torch.from_numpy(np.stack(part).astype(np.float32))[:, None].to(DEVICE)
                 for part in (images, [function(image) for image in images]))


def train(network: nn.Module, function, seed: int, steps: int, pictures: int = 1024) -> float:
    x, y = data(function, pictures, seed)
    optimizer = torch.optim.Adam([p for p in network.parameters() if p.requires_grad], 0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    network.to(DEVICE).train()
    for _ in range(steps):
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        loss = error(network(x[index]), y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    x, y = data(function, 64, 10_000)
    with torch.no_grad():
        return error(network.eval()(x), y).sqrt().item()


if __name__ == "__main__":
    only = sys.argv[1:] or [None, None]
    for task, function in TASKS.items():
        if only[0] and not task.startswith(only[0]):
            continue
        print(f"{task}: error of an empty answer {data(function, 64, 10_000)[1].square().mean().sqrt():.3f}")
        for skip in [only[1]] if only[1] else SKIPS:
            errors, signs = [], []
            for seed in range(3):
                torch.manual_seed(seed)
                network = SkipNetwork(skip)
                errors.append(round(train(network, function, seed, 2000), 3))
                signs.append(round(network.s.item(), 2) if skip == "sign" else [round(v, 2) for v in network.ab.tolist()])
            print(f"  {skip:8} error {errors}" + (f"  learned {signs}" if skip in ("learned", "sign") else ""), flush=True)
    if only[0]:
        sys.exit()
    network = HMaxima()
    exact = lambda image: reconstruction(image - TRUE_H, image, footprint=np.ones((3, 3)))
    e = train(network, exact, 0, 300, pictures=128)
    print(f"h-maxima: right h {TRUE_H}, learned {network.h.item():.4f} (started at 0.05), error {e:.5f}")
