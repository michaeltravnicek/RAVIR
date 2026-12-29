# Description:
# A deeper pre-encoder in the full resolution, h = h + block(h), x' = x + s * h, in front of the U-Net with ResNet18.
# Name of a variant = kind + depth + options, for example morph4+skip+tree:
#   morph / conv     MorphologicalBlock and the equally large ConvolutionalBlock from morph_network.py
#   choice / gated   ChoiceBlock with and without morphology (the choice of the operation in every pixel)
#   none0            no pre-encoder
#   +skip            the features go also around the U-Net to its answer
#   +tree            six more input maps: area top-hats of the picture from the max-tree and the min-tree (trees.py)
#   +paste           augmentation: small objects of another picture are pasted into the picture
#   +long            twice as many steps (3000)
#   python deep.py --jobs jobs.txt     every line: variant frozen pictures seed lr block_lr folder

import argparse
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from blocks import disc
from toy import make
from train import BATCH, HERE, STEPS, Network, augment, fast_dilate, loss_function
from trees import tree_maps

from morph_network import ChoiceBlock, ConvolutionalBlock, MorphologicalBlock, parameter_groups

KINDS = {"morph": MorphologicalBlock, "conv": ConvolutionalBlock, "choice": ChoiceBlock, "gated": partial(ChoiceBlock, morphological=False)}
TESTS = {"tune": (128, 20_000), "final": (256, 30_000)}


class DeepPreEncoder(nn.Module):
    """[N, 1 + maps, H, W] -> x' with `out` channels and the features. The first channel is the picture."""

    def __init__(self, kind: str, depth: int, inputs: int = 1, width: int = 32, out: int = 3):
        super().__init__()
        self.first = nn.Conv2d(inputs, width, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.ModuleList(KINDS[kind](width, width) for _ in range(depth))
        self.last = nn.Conv2d(width, out, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.first(torch.cat([(x[:, :1] - 0.45) / 0.22, x[:, 1:] * 10], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return x[:, :1] + self.last(h) * 0.22, h


class DeepNetwork(nn.Module):
    def __init__(self, variant: str, seed: int):
        super().__init__()
        name, *options = variant.split("+")
        kind, depth = re.fullmatch(r"([a-z]+)(\d+)", name).groups()
        base = Network("none", False, seed)  # the same start of the decoder in every variant
        self.unet, self.mean, self.std = base.unet, nn.Buffer(base.mean), nn.Buffer(base.std)
        self.tree, inputs = "tree" in options, 7 if "tree" in options else 1
        self.pre = DeepPreEncoder(kind, int(depth), inputs) if kind != "none" else None
        self.around = None
        if "skip" in options:
            self.around = nn.Sequential(nn.Conv2d(32 if self.pre else inputs, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 3, padding=1))
            nn.init.zeros_(self.around[2].weight)
            nn.init.zeros_(self.around[2].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.unet.encoder.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        x = x if self.tree else x[:, :1]
        new, h = self.pre(x) if self.pre else (x[:, :1].expand(-1, 3, -1, -1), torch.cat([(x[:, :1] - 0.45) / 0.22, x[:, 1:] * 10], dim=1))
        z = ((new - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.unet(z)
        return logits.float() + (self.around(h) if self.around else 0)


def paste(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Small objects of the next picture in the batch (turned and moved) are added to the picture. The object without its
    background is picture - opening for the bright ones and picture - closing for the dark ones."""
    shift = [int(torch.randint(0, x.shape[-1], ())) for _ in range(2)]
    k = int(torch.randint(0, 4, ()))
    move = lambda v: v.roll(1, 0).rot90(k, (-2, -1)).roll(shift, (-2, -1))
    a, b, w = move(x), move(y)[:, None], disc(9).to(x)
    erode = lambda v: -fast_dilate(-v, w)
    alone = torch.where(b == 1, a - fast_dilate(erode(a), w), torch.where(b == 2, a - erode(fast_dilate(a, w)), 0.0))
    near = F.max_pool2d((y > 0).float()[:, None], 5, 1, 2) > 0  # objects do not touch each other
    use = (b > 0) & ~near
    return (x + alone * use).clamp(0, 1), torch.where(use, b, y[:, None])[:, 0]


@torch.no_grad()
def evaluate(net: nn.Module, x: Tensor, y: Tensor) -> dict:
    net.eval()
    found = torch.cat([net(part).argmax(1) for part in x.split(BATCH)])
    dice = [2 * ((found == c) & (y == c)).sum().item() / max(1, ((found == c).sum() + (y == c).sum()).item()) for c in (1, 2)]
    return {"dice": sum(dice) / 2, "bright": dice[0], "dark": dice[1]}


def data(pictures: int, seed: int, tree: bool) -> tuple[Tensor, Tensor]:
    x, y = make(pictures, seed)
    return (torch.cat([x, tree_maps(x, f"{pictures}_{seed}")], dim=1) if tree else x).cuda(), y.cuda()


def run(variant: str, frozen: bool, pictures: int, seed: int, lr: float, block_lr: float, test: tuple[Tensor, Tensor],
        steps: int = STEPS) -> tuple[nn.Module, dict]:
    start = time.time()
    steps = 2 * steps if "+long" in variant else steps
    torch.manual_seed(seed)
    net = DeepNetwork(variant, seed).cuda()
    net.unet.to(memory_format=torch.channels_last)
    net.unet.encoder.requires_grad_(not frozen)
    x, y = data(pictures, 1000 + seed, net.tree)
    groups = [{"params": [p for n, p in net.unet.named_parameters() if not n.startswith("encoder")], "lr": lr}]
    if not frozen:
        groups.append({"params": list(net.unet.encoder.parameters()), "lr": lr / 10})
    new = nn.ModuleList(m for m in (net.pre, net.around) if m is not None)
    if len(new):
        groups += parameter_groups(new, block_lr)
    optimizer = torch.optim.Adam(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    torch.manual_seed(seed)
    net.train()
    for _ in range(steps):
        index = torch.randint(0, pictures, (BATCH,)).cuda()
        a, b = augment(x[index], y[index])
        if "paste" in variant:
            a, b = paste(a, b)
        loss = loss_function(net(a), b)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(new.parameters(), 1.0) if len(new) else None
        optimizer.step()
        schedule.step()
    return net, {"arm": variant, "frozen": int(frozen), "pictures": pictures, "seed": seed, "lr": lr, "block_lr": block_lr, "steps": steps,
                 "loss": loss.item(), **evaluate(net, *test), "parameters": sum(p.numel() for p in new.parameters()),
                 "seconds": round(time.time() - start, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    tests = {}
    for line in Path(args.jobs).read_text().splitlines()[args.part::args.parts]:
        variant, frozen, pictures, seed, lr, block_lr, folder = line.split()
        out = HERE / "results" / folder / f"{variant}_{frozen}_{pictures}_{seed}_{lr}_{block_lr}.json"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        kind = "tune" if folder.startswith("tune") else "final"
        if kind not in tests:
            tests[kind] = data(*TESTS[kind], tree=True)  # networks without +tree take only the first channel
        net, result = run(variant, frozen == "1", int(pictures), int(seed), float(lr), float(block_lr), tests[kind])
        if kind == "final":
            torch.save(net.state_dict(), out.with_suffix(".pt"))
        out.write_text(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
