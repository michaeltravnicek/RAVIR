# Description:
# Five ways from the literature to make the choice between erosion, dilation and convolution really depend on the
# picture. The network is the one from network.py with --se softmax (weights of the three branches have the sum 1), only
# the choice or the operations are changed:
#   temperature  the choice is nearly even at the beginning and sharpens later (Chen et al. 2020, Dynamic Convolution)
#   gumbel       random noise in the choice during the training (Veit and Belongie 2018, ConvNet-AIG)
#   smooth       weighted average instead of the hard maximum, so all pixels of the element learn (Kirszenberg et al.
#                2021, SMorph)
#   statistics   the choice also sees the maximum, minimum and standard deviation (Woo et al. 2018, CBAM, Lee et al. 2019,
#                SRM), not only the average
#   local        the choice is made for every pixel, from the average of its neighborhood instead of the whole picture
#   pixel        the choice is made for every pixel by two small convolutions
#   block_choice / block_gated   the larger block used on RAVIR (morph_network.py) and the same without morphology
#   only_...     the layers have only erosion and dilation, no convolution: only_original with the original SE (sigmoid, no
#                normalization), the others as above
#   gated_conv   the comparison for pixel: the same choice, but all three branches are convolutions, no morphology
#
# Usage:
#   python ideas.py mixed temperature --seed 0
#   python ideas.py both pixel --seed 0
#   python ideas_plots.py

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from data import NOISES, batch, white_side
from network import BRANCHES, PlainCNN, dilate

RESULTS = Path(__file__).parent / "results" / "ideas"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW = 17  # neighborhood of the choice "local", there is about one dot in every 9 x 9 pixels
CLEAN = 0.015  # below this error for both kinds of noise the network has learned a clean opening and closing


def smooth_dilate(x: Tensor, w: Tensor, sharpness: float) -> Tensor:
    """Average of x(p - q) + w(q) weighted by softmax(sharpness * ...), for a large sharpness it is the maximum."""
    k = w.shape[-1]
    values = F.unfold(F.pad(x, [k // 2] * 4, value=-1e4), k) + w.flip(0, 1).reshape(1, -1, 1)
    return (values * (values * sharpness).softmax(1)).sum(1).view_as(x)


class Choice(nn.Module):
    """Weights of the branches with the sum 1, [B, 3, 1, 1] for the whole picture or [B, 3, H, W] for every pixel.
    original: Squeeze and Excitation from the paper, every weight is 0 to 1 on its own."""

    def __init__(self, where: str = "picture", statistics: bool = False, gumbel: bool = False, original: bool = False,
                 branches: int = len(BRANCHES)):
        super().__init__()
        self.where, self.statistics, self.gumbel, self.temperature = where, statistics, gumbel, 1.0
        self.original = original
        channels, k = branches * (4 if statistics else 1), 5 if where == "pixel" else 1
        hidden = 4 if where == "pixel" else 8
        self.normalize = nn.Identity() if original else nn.BatchNorm2d(channels, affine=False)
        self.layers = nn.Sequential(nn.Conv2d(channels, hidden, k, padding=k // 2), nn.ReLU(),
                                    nn.Conv2d(hidden, branches, k, padding=k // 2))

    def pool(self, x: Tensor) -> Tensor:
        if self.where == "pixel":
            return x
        window = {"kernel_size": WINDOW, "stride": 1, "padding": WINDOW // 2}
        if self.where == "local":
            average = lambda v: F.avg_pool2d(v, **window, count_include_pad=False)
            maximum = lambda v: F.max_pool2d(v, **window)
        else:
            average, maximum = lambda v: v.mean((2, 3), keepdim=True), lambda v: v.amax((2, 3), keepdim=True)
        mean = average(x)
        if not self.statistics:
            return mean
        deviation = (average(x ** 2) - mean ** 2).clamp(min=1e-6).sqrt()
        return torch.cat([mean, maximum(x), -maximum(-x), deviation], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        scores = self.layers(self.normalize(self.pool(x)))
        if self.original:
            return scores.sigmoid()
        if self.gumbel and self.training:
            scores = scores - torch.empty_like(scores).exponential_().log()
        return (scores / self.temperature).softmax(1)


class Layer(nn.Module):
    def __init__(self, smooth: bool, morphology: bool = True, convolution: bool = True, k: int = 5, **choice):
        super().__init__()
        self.others = None if morphology else nn.Conv2d(1, 2, k, padding=k // 2, padding_mode="replicate")
        self.erosion = nn.Parameter(-0.05 * torch.rand(k, k))
        self.dilation = nn.Parameter(-0.05 * torch.rand(k, k))
        self.convolution = nn.Conv2d(1, 1, k, padding=k // 2, padding_mode="replicate") if convolution else None
        self.choice = Choice(branches=2 + convolution, **choice)
        self.smooth, self.sharpness = smooth, 1.0

    def dilate(self, x: Tensor, w: Tensor) -> Tensor:
        return smooth_dilate(x, w, self.sharpness) if self.smooth else dilate(x, w)

    def forward(self, x: Tensor, weights: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Returns the output and the weights of the branches, `weights` replace the choice."""
        if self.others is None:
            others = [-self.dilate(-x, self.erosion.flip(0, 1)), self.dilate(x, self.dilation)]
        else:
            others = [self.others(x)]
        branches = torch.cat(others if self.convolution is None else [*others, self.convolution(x)], dim=1)
        weights = self.choice(branches) if weights is None else weights
        return (branches * weights).sum(1, keepdim=True), weights


class ChoiceNetwork(nn.Module):
    def __init__(self, temperature: float = 1.0, warmup: float = 0.5, smooth: tuple[float, float] | None = None,
                 balance: float = 0.0, **choice):
        super().__init__()
        self.temperature, self.warmup, self.sharpness, self.balance = temperature, warmup, smooth, balance
        self.first, self.second = (Layer(smooth is not None, **choice) for _ in range(2))
        self.progress(0.0)

    def progress(self, done: float) -> None:
        """`done` grows from 0 to 1 during the training. The temperature falls linearly to 1 in the first `warmup` part
        and stays there, the sharpness of smooth morphology grows geometrically all the time."""
        for layer in (self.first, self.second):
            layer.choice.temperature = 1 + (self.temperature - 1) * max(0.0, 1 - done / self.warmup)
            if self.sharpness:
                start, end = self.sharpness
                layer.sharpness = start * (end / start) ** done

    def run(self, x: Tensor, weights: tuple = (None, None)) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Image after layer 1, output, weights in layer 1 and in layer 2."""
        middle, first = self.first(x, weights[0])
        output, second = self.second(F.relu(middle), weights[1])
        return middle, output, first, second

    def forward(self, x: Tensor) -> Tensor:
        return self.run(x)[1]

    def loss(self, x: Tensor, y: Tensor, done: float) -> Tensor:
        _, output, *weights = self.run(x)
        loss = error(output, y)
        if self.balance:  # every branch should be used in a third of the batch, the demand fades out during the warmup
            uneven = sum(((w.mean((0, 2, 3)) - 1 / len(BRANCHES)) ** 2).sum() for w in weights)
            loss = loss + self.balance * max(0.0, 1 - done / self.warmup) * uneven
        return loss


# Temperature 5 (tried 5, 10, 30) and sharpness 10 -> 50 (tried also a constant 20 and others up to 100) were chosen with
# other training seeds and other pictures than the final evaluation.
SMOOTH = {"smooth": (10.0, 50.0)}
VARIANTS = {
    "softmax": {},
    "temperature": {"temperature": 5.0},
    "gumbel": {"gumbel": True},
    "gumbel_balance": {"gumbel": True, "balance": 0.1},
    "smooth": SMOOTH,
    "statistics": {"statistics": True},
    "temperature_gumbel_statistics": {"temperature": 5.0, "gumbel": True, "statistics": True},
    "smooth_statistics": SMOOTH | {"statistics": True},
    "local": {"where": "local"},
    "pixel": {"where": "pixel"},
    "smooth_statistics_local": SMOOTH | {"statistics": True, "where": "local"},
    "smooth_pixel": SMOOTH | {"where": "pixel"},
    "only_original": {"convolution": False, "original": True},
    "only_softmax": {"convolution": False},
    "only_statistics": {"convolution": False, "statistics": True},
    "only_smooth_statistics": SMOOTH | {"convolution": False, "statistics": True},
    "gated_conv": {"where": "pixel", "morphology": False},
}
BLOCKS = {"block_choice": True, "block_gated": False}  # two blocks as in the network for RAVIR, 8 channels per branch
PLAIN = {"plain": 5, "plain_wide": 27, "plain_large": 224}  # ordinary CNNs with 256, 1378 and 11425 parameters


def error(output: Tensor, y: Tensor) -> Tensor:
    """Mean squared error, pixels without an answer (nan) are not counted."""
    known = ~y.isnan()
    return ((output - torch.where(known, y, 0.0)) ** 2 * known).sum() / known.sum()


def by_side(output: Tensor, y: Tensor, white: Tensor) -> list[float]:
    return [error(output, torch.where(side, y, torch.nan)).sqrt().item() for side in (white, ~white)]


def train(network: nn.Module, task: str, seed: int, steps: int, lr: float = 0.01) -> None:
    """The same training as in train.py."""
    x, y = (part.to(DEVICE) for part in batch(task, 2048, np.random.default_rng(seed)))
    optimizer = torch.optim.Adam([p for p in network.parameters() if p.requires_grad], lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    network.train()
    for step in range(steps):
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        if isinstance(network, ChoiceNetwork):
            network.progress(step / steps)
            loss = network.loss(x[index], y[index], step / steps)
        else:
            loss = error(network(x[index]), y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    network.eval()
    if isinstance(network, ChoiceNetwork):
        network.progress(1.0)


@torch.no_grad()
def evaluate(network: nn.Module, task: str, seed: int = 10_000) -> dict:
    x, y = (part.to(DEVICE) for part in batch(task, 64, np.random.default_rng(seed)))
    white = white_side(task, 64, np.random.default_rng(seed)).to(DEVICE)
    result = {"parameters": sum(p.numel() for p in network.parameters())}
    if isinstance(network, ChoiceNetwork):
        middle, output, *weights = network.run(x)
        weights = [w.expand(-1, -1, *x.shape[2:]) for w in weights]
        same = [w.mean((0, 2, 3), keepdim=True) for w in weights]
        # without the convolution its weight is 0, the plots expect three branches
        weights = [F.pad(w, (0, 0, 0, 0, 0, len(BRANCHES) - w.shape[1])) for w in weights]
        # average weights for white and for black noise, [noise, layer, branch]
        result["weights"] = torch.stack([torch.stack([w.movedim(1, 3)[side[:, 0]].mean(0) for w in weights])
                                         for side in (white, ~white)]).cpu()
        result["constant"] = error(network.run(x, same)[1], y).sqrt().item()
        result["pictures"] = {"input": x[:4], "answer": y[:4], "middle": middle[:4], "output": output[:4],
                              "maps": torch.stack([w[:4] for w in weights], 1)}
    else:
        output = network(x)
        result["pictures"] = {"output": output[:4]}
    result["pictures"] = {k: v.cpu() for k, v in result["pictures"].items()}
    return result | {"error": error(output, y).sqrt().item(), "sides": by_side(output, y, white)}


def make(variant: str) -> nn.Module:
    if variant in BLOCKS:
        sys.path.append(str(Path(__file__).resolve().parent.parent))
        from morph_network import ChoiceBlock
        first, second = (ChoiceBlock(c, 16, morphological=BLOCKS[variant]) for c in (1, 16))
        return nn.Sequential(first, nn.ReLU(), second, nn.Conv2d(16, 1, 1))
    return PlainCNN(PLAIN[variant]) if variant in PLAIN else ChoiceNetwork(**VARIANTS[variant])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["mixed", "both"])
    parser.add_argument("variant", choices=[*VARIANTS, *BLOCKS, *PLAIN])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    network = make(args.variant).to(DEVICE)
    train(network, args.task, args.seed, args.steps)
    result = evaluate(network, args.task)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save({"task": args.task, "variant": args.variant, "seed": args.seed, "network": network.state_dict(),
                **result}, args.out / f"{args.task}_{args.variant}_{args.seed}.pt")
    print(f"{args.task} {args.variant} seed {args.seed}: error {result['error']:.4f} (white {result['sides'][0]:.4f}, "
          f"black {result['sides'][1]:.4f}), with constant weights {result.get('constant', float('nan')):.4f}, "
          f"{result['parameters']} parameters")
    if "weights" in result:
        for noise, weights in zip(NOISES, result["weights"].numpy().round(2)):
            print(f"  {noise}: layer 1 {weights[0]}, layer 2 {weights[1]}")
