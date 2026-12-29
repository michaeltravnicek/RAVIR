# Description:
# h-maxima as a layer of a network, computed on the max-tree from Higra instead of a repeated dilation. In the max-tree
# every node is a connected bright region, its parent is the larger region around it. For a node m with the gray value
# alt(m) and the highest value inside top(m):
#   hmax    h-maxima = max over the node of the pixel and all its ancestors of min(alt(m), top(m) - h). Maxima lower than
#           h disappear, the others are cut by h.
#   height  a region stays when top(m) - alt(parent) > h, otherwise it is removed. The remaining maxima are not cut.
#           The decision is soft in the training (sigmoid), so that h gets a gradient, and hard in the evaluation.
#   area    as height, but only regions which are also smaller than a learned area are removed (two learned numbers)
# The tree only says which pixels the result comes from, the values are then taken from the picture by PyTorch, so the
# gradient flows into h and also into the picture (the idea is from Perret and Cousty, arXiv 2101.08063).
#
# Task: bright dots with the same shapes, weak ones (contrast 0.05 to 0.15) and strong ones (0.3 to 0.4). The weak ones
# should disappear, the strong ones stay.
#
# Usage:
#   python hmax.py check
#   python hmax.py hmax --seed 0          also height, area, conv, morph
#   python hmax.py height --pictures 16
#   python hmax.py cnn --lr 0.001
#   python hmax.py plot

import argparse
import json
import time
from pathlib import Path

import higra as hg
import numpy as np
import torch
from torch import Tensor, nn

from data import SIZE, picture
from ideas import DEVICE
from residual import Block, rmse

RESULTS = Path(__file__).parent / "results" / "hmax"


class MaxTree:
    """The tree of one picture and for every node the pixel with its value and the pixel with its highest value."""

    def __init__(self, image: np.ndarray):
        flat = image.ravel().astype(np.float64)
        self.tree, self.alt = hg.component_tree_max_tree(hg.get_8_adjacency_graph(image.shape), image.astype(np.float64))
        self.area = torch.from_numpy(hg.attribute_area(self.tree)[self.tree.num_leaves():]).float()
        leaves, parents = self.tree.num_leaves(), self.tree.parents()
        self.parent = parents[leaves:] - leaves  # of the inner nodes, leaves are pixels
        self.node = parents[:leaves] - leaves    # node of every pixel
        self.pixel = np.zeros(len(self.parent), np.int64)
        self.pixel[self.node] = np.arange(leaves)
        self.highest = self.pixel.copy()
        for m in range(len(self.parent) - 1):  # children have smaller indices than parents
            if flat[self.highest[m]] > flat[self.highest[self.parent[m]]]:
                self.highest[self.parent[m]] = self.highest[m]


def h_maxima(x: Tensor, h: Tensor, tree: MaxTree) -> Tensor:
    flat = x.reshape(-1)
    alt, cut = flat[tree.pixel], flat[tree.highest] - h
    value = torch.minimum(alt, cut).detach().cpu().numpy()
    winner = np.arange(len(value))
    for m in range(len(value) - 2, -1, -1):  # from the root to the leaves
        if value[winner[tree.parent[m]]] > value[m]:
            winner[m] = winner[tree.parent[m]]
    return torch.minimum(alt, cut)[winner[tree.node]].view_as(x)


def height_filter(x: Tensor, h: Tensor, tree: MaxTree, softness: float | None,
                  log_area: Tensor | None = None) -> Tensor:
    flat, parent = x.reshape(-1), torch.from_numpy(tree.parent)
    alt = flat[tree.pixel]
    below = alt[parent]
    height = flat[tree.highest] - below
    keep = (height > h).float() if softness is None else ((height - h) / softness).sigmoid()
    if log_area is not None:
        large = tree.area.log() - log_area
        large = (large > 0).float() if softness is None else (large / 0.3).sigmoid()
        keep = 1 - (1 - keep) * (1 - large)
    step = keep * (alt - below)  # the root is its own parent, its step is 0
    return (alt[-1] + PathSum.apply(step, tree))[tree.node].view_as(x)


class PathSum(torch.autograd.Function):
    """Sum of the values from the root to every node, backwards the sum over the subtree."""

    @staticmethod
    def forward(ctx, step: Tensor, tree: MaxTree) -> Tensor:
        ctx.parent = tree.parent
        total = step.numpy().copy()
        for m in range(len(total) - 2, -1, -1):
            total[m] += total[tree.parent[m]]
        return torch.from_numpy(total)

    @staticmethod
    def backward(ctx, grad: Tensor):
        total = grad.numpy().copy()
        for m in range(len(total) - 1):
            total[ctx.parent[m]] += total[m]
        return torch.from_numpy(total), None


class TreeFilter(nn.Module):
    """One learned number h, for the kind area also the area. Trees of the same picture are remembered."""

    def __init__(self, kind: str, h: float = 0.02):
        super().__init__()
        self.kind, self.h, self.trees = kind, nn.Parameter(torch.tensor(h)), {}
        self.log_area = nn.Parameter(torch.tensor(3.0)) if kind == "area" else None

    def forward(self, x: Tensor) -> Tensor:
        output = []
        for image in x[:, 0]:
            key = image.detach().numpy().tobytes()
            if key not in self.trees:
                self.trees[key] = MaxTree(image.detach().numpy())
            output.append(h_maxima(image, self.h, self.trees[key]) if self.kind == "hmax" else
                          height_filter(image, self.h, self.trees[key], 0.03 if self.training else None, self.log_area))
        return torch.stack(output)[:, None]


def data(n: int, seed: int) -> tuple[Tensor, Tensor]:
    rng, pairs = np.random.default_rng(seed), []
    for _ in range(n):
        clean = picture(rng, ())
        layers = []
        for low, high in ((0.3, 0.4), (0.05, 0.15)):
            dots = np.zeros_like(clean)
            for x, y in rng.integers(0, SIZE - 2, (20, 2)):
                s = rng.integers(1, 4)
                dots[y:y + s, x:x + s] = rng.uniform(low, high)
            layers.append(dots)
        strong, weak = layers
        pairs.append((clean + np.maximum(strong, weak), clean + strong))
    return tuple(torch.from_numpy(np.stack(part).astype(np.float32))[:, None] for part in zip(*pairs))


def check() -> None:
    from skimage.morphology import reconstruction
    x, _ = data(8, 5)
    worst = 0.0
    for image in x[:, 0]:
        for h in (0.03, 0.1, 0.25):
            right = reconstruction(image.double().numpy() - h, image.double().numpy(), footprint=np.ones((3, 3)))
            worst = max(worst, np.abs(h_maxima(image.double(), torch.tensor(h, dtype=torch.float64), MaxTree(image.double().numpy())).numpy() - right).max())
    print(f"h-maxima against scikit-image: largest difference {worst:.1e}")
    rng = np.random.default_rng(0)
    image = torch.tensor(rng.random((7, 7)), requires_grad=True)
    h, tree = torch.tensor(0.21, dtype=torch.float64, requires_grad=True), MaxTree(image.detach().numpy())
    print("gradient h-maxima:", torch.autograd.gradcheck(lambda a, b: h_maxima(a, b, tree), (image, h), eps=1e-7, atol=1e-5))
    print("gradient height:  ", torch.autograd.gradcheck(lambda a, b: height_filter(a, b, tree, 0.03), (image, h), eps=1e-7, atol=1e-5))
    images = [i.numpy() for i in x[:, 0]]
    start = time.time()
    trees = [MaxTree(i) for i in images]
    middle = time.time()
    for i, t in zip(x[:, 0], trees):
        h_maxima(i, torch.tensor(0.1), t)
    print(f"one 64 x 64 picture: tree {(middle - start) / 8 * 1000:.1f} ms, h-maxima {(time.time() - middle) / 8 * 1000:.1f} ms")


class LargeCNN(nn.Module):
    """A generous comparison: x + four convolutions with 16 channels, 13 649 parameters, it sees 17 pixels."""

    def __init__(self):
        super().__init__()
        c = [1, 16, 16, 16, 1]
        layers = [layer for a, b in zip(c, c[1:]) for layer in (nn.Conv2d(a, b, 5, padding=2, padding_mode="replicate"), nn.ReLU())]
        self.layers = nn.Sequential(*layers[:-1])

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


def run(kind: str, seed: int, pictures: int, lr: float | None = None) -> dict:
    torch.manual_seed(seed)
    tree = kind in ("hmax", "height", "area")
    device, steps, usual = ("cpu", 300, 0.005) if tree else (DEVICE, 4000, 0.01)
    network = TreeFilter(kind) if tree else LargeCNN() if kind == "cnn" else nn.Sequential(*[Block({"conv": "conv_wide"}.get(kind, kind)) for _ in range(4)])
    network.to(device)
    x, y = (part.to(device) for part in data(pictures, seed))
    optimizer = torch.optim.Adam(network.parameters(), lr or usual)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        index = torch.randint(0, len(x), (8,), device=device)
        loss = (network(x[index]) - y[index]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    network.eval()
    x, y = (part.to(device) for part in data(64, 10_000))
    with torch.no_grad():
        output = network(x)
    result = {"kind": kind, "seed": seed, "lr": lr or usual, "pictures": pictures, "error": rmse(output, y), "unchanged": rmse(x, y),
              "parameters": sum(p.numel() for p in network.parameters())} | ({"h": network.h.item()} if tree else {}) | (
        {"area": network.log_area.exp().item()} if kind == "area" else {})
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"{kind}_{pictures}_{seed}" + (f"_lr{lr}" if lr else "")
    (RESULTS / f"{name}.json").write_text(json.dumps(result) + "\n")
    np.savez_compressed(RESULTS / f"{name}.npz", output=output[:4, 0].cpu())
    return result


def plot() -> None:
    import matplotlib.pyplot as plt
    from plots import show
    names = {"hmax": "h-max", "height": "filtr výšky", "area": "filtr výšky a plochy", "morph": "morfologické bloky", "conv": "malá konvoluce", "cnn": "velká konvoluce"}
    # with the learning rate 0.01 most of the convolutional networks learned nothing, with 0.001 all of them did
    ending = {"conv": "_lr0.001", "cnn": "_lr0.001"}
    for pictures in (1024, 16):
        for kind in names:
            r = [json.loads(f.read_text()) for f in sorted(RESULTS.glob(f"{kind}_{pictures}_[0-9]{ending.get(kind, '')}.json"))]
            if r:
                print(pictures, kind.ljust(7), r[0]["parameters"], "parameters, mean %.4f" % np.mean([d["error"] for d in r]),
                      [round(d["error"], 4) for d in r], [round(d["h"], 3) for d in r if "h" in d], [round(d["area"]) for d in r if "area" in d], "unchanged %.4f" % r[0]["unchanged"])
    x, y = data(64, 10_000)
    figure, axes = plt.subplots(3, 8, figsize=(17, 6.8), layout="constrained")
    for i, row in enumerate(axes):
        show(row[0], x[i, 0], "vstup" if i == 0 else ""), show(row[1], y[i, 0], "správně" if i == 0 else "")
        for ax, kind in zip(row[2:], names):
            show(ax, np.load(RESULTS / f"{kind}_1024_0{ending.get(kind, '')}.npz")["output"][i], names[kind] if i == 0 else "")
    figure.suptitle("Slabé tečky mají zmizet, výrazné zůstat", fontsize=12)
    figure.savefig(RESULTS.parent / "hmax.png", dpi=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "plot", "hmax", "height", "area", "conv", "cnn", "morph"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pictures", type=int, default=1024)
    parser.add_argument("--lr", type=float, help="learning rate, usually 0.01 for the networks and 0.005 for the trees")
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"check": check, "plot": plot}[args.what]() if args.what in ("check", "plot") else print(json.dumps(run(args.what, args.seed, args.pictures, args.lr)))
