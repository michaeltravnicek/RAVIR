# Description:
# Morphological residual block: x + s * (F(x) - x), F = two layers with erosion, dilation and a choice between them.
# s = 0 leaves the picture unchanged, s = 1 gives the operation itself (opening, closing), s < 0 strengthens the details.
#   morph     x + s * (F(x) - x), s starts at 0
#   resnet    x + s * F(x), s starts at 0, the usual residual block with the same F
#   chain     F(x), no skip
#   conv      x + G(x), G = convolution, ReLU, convolution with slightly more parameters
#   beside    x + s * (F(x) - x) + G(x), morphology and convolution next to each other
#   after     y = x + s * (F(x) - x), then y + G(y), the convolution repairs what the morphology did
#   conv_wide conv with 12 channels instead of 6, slightly more parameters than beside and after
# Tasks:
#   opening   the right answer is s = 1
#   details   2 * picture - opening, the right answer is s = -1
#   clean     white and black noise in one picture, the answer is the picture before the noise was added. It is not made by
#             morphology. Two blocks are needed, for example opening and closing.
#
# Usage:
#   python residual.py clean morph --blocks 2 --seed 0
#   python residual.py clean beside --blocks 4 --steps 6000 --pictures 16
#   python residual.py table        all results and the picture results/residual.png

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from data import add_noise, closing, opening, picture
from ideas import DEVICE, ChoiceNetwork

RESULTS = Path(__file__).parent / "results" / "residual"
TASKS, KINDS = ("opening", "details", "clean"), ("morph", "resnet", "chain", "conv", "beside", "after", "conv_wide")


def convolutions(channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(1, channels, 5, padding=2, padding_mode="replicate"), nn.ReLU(),
                         nn.Conv2d(channels, 1, 5, padding=2, padding_mode="replicate"))


class Block(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.s = nn.Parameter(torch.tensor(0.0)) if kind in ("morph", "resnet", "beside", "after") else None
        self.inside = convolutions({"conv": 6, "conv_wide": 12}[kind]) if kind.startswith("conv") else \
            ChoiceNetwork(convolution=False, statistics=True)
        self.convolution = convolutions(6) if kind in ("beside", "after") else None

    def forward(self, x: Tensor) -> Tensor:
        f = self.inside(x)
        if self.convolution is not None:
            y = x + self.s * (f - x)
            return y + self.convolution(x if self.kind == "beside" else y)
        return {"morph": lambda: x + self.s * (f - x), "resnet": lambda: x + self.s * f, "chain": lambda: f,
                "conv": lambda: x + f, "conv_wide": lambda: x + f}[self.kind]()


def data(task: str, n: int, seed: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(n):
        clean = picture(rng, ())
        image = add_noise(clean, rng, (1.0, 0.0) * 2)
        pairs.append((image, {"opening": lambda: opening(image), "details": lambda: 2 * image - opening(image),
                              "clean": lambda: clean}[task]()))
    return tuple(torch.from_numpy(np.stack(part).astype(np.float32))[:, None].to(DEVICE) for part in zip(*pairs))


def rmse(a: Tensor, b: Tensor) -> float:
    return (a - b).square().mean().sqrt().item()


def describe(network: nn.Sequential, x: Tensor) -> list[str]:
    """What every block does: the average weights of erosion and dilation in its two layers and s."""
    rows = []
    for block in network:
        if not block.kind.startswith("conv"):
            first, second = (w.mean((0, 2, 3)).tolist() for w in block.inside.run(x)[2:])
            name = " + ".join(f"{e:.2f}/{d:.2f}" for e, d in (first, second))
            rows.append(name + (f", s {block.s.item():+.2f}" if block.s is not None else ""))
        x = block(x)
    return rows


def run(task: str, kind: str, blocks: int, seed: int, steps: int, pictures: int = 1024) -> dict:
    torch.manual_seed(seed)
    network = nn.Sequential(*[Block(kind) for _ in range(blocks)]).to(DEVICE)
    x, y = data(task, pictures, seed)
    optimizer = torch.optim.Adam(network.parameters(), 0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        index = torch.randint(0, len(x), (8,), device=DEVICE)
        loss = (network(x[index]) - y[index]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    network.eval()
    with torch.no_grad():
        train_error = rmse(network(x[:64]), y[:64])
    x, y = data(task, 64, 10_000)
    with torch.no_grad():
        output = network(x)
        result = {"task": task, "kind": kind, "blocks": blocks, "seed": seed, "error": rmse(output, y), "train_error": train_error, "pictures": pictures,
                  "parameters": sum(p.numel() for p in network.parameters()), "inside": describe(network, x)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"{task}_{kind}_{blocks}_{seed}" + (f"_steps{steps}" if steps != 2000 else "") + (f"_pictures{pictures}" if pictures != 1024 else "")
    (RESULTS / f"{name}.json").write_text(json.dumps(result) + "\n")
    np.savez_compressed(RESULTS / f"{name}.npz", output=output[:4, 0].cpu())
    return result


def table() -> None:
    import matplotlib.pyplot as plt
    from plots import show
    runs = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("*_[0-9].json"))]
    for task in TASKS:
        x, y = data(task, 64, 10_000)
        print(f"{task}: unchanged picture {rmse(x, y):.3f}", end="")
        if task == "clean":
            images = [i[0].cpu().numpy() for i in x]
            for name, f in (("opening + closing", lambda i: closing(opening(i))), ("closing + opening", lambda i: opening(closing(i)))):
                print(f", {name} {rmse(torch.from_numpy(np.stack([f(i) for i in images]))[:, None].to(DEVICE), y):.3f}", end="")
        print()
        for blocks in (1, 2, 4):
            for kind in KINDS:
                r = [run for run in runs if (run["task"], run["kind"], run["blocks"]) == (task, kind, blocks)]
                if r:
                    e = [run["error"] for run in r]
                    print(f"  {blocks} x {kind:9} {r[0]['parameters']:5} parameters  mean {np.mean(e):.3f}  " + " ".join(f"{v:.3f}" for v in e))
    x, y = data("clean", 64, 10_000)
    kinds = {"morph": "jen morfologie", "conv": "jen konvoluce", "beside": "morfologie + konvoluce vedle",
             "after": "morfologie, pak konvoluce", "conv_wide": "větší konvoluce"}
    figure, axes = plt.subplots(3, 7, figsize=(15, 6.8), layout="constrained")
    for i, row in enumerate(axes):
        show(row[0], x[i, 0].cpu(), "vstup"), show(row[1], y[i, 0].cpu(), "správně")
        for ax, kind, name in zip(row[2:], kinds, kinds.values()):
            show(ax, np.load(RESULTS / f"clean_{kind}_4_0.npz")["output"][i], name if i == 0 else "")
    figure.suptitle("Čištění bílého i černého šumu, 4 bloky, první start", fontsize=12)
    figure.savefig(RESULTS.parent / "residual.png", dpi=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=[*TASKS, "table"])
    parser.add_argument("kind", nargs="?", choices=KINDS)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--pictures", type=int, default=1024, help="for the training")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.task, args.kind, args.blocks, args.seed, args.steps, args.pictures))) if args.kind else table()
