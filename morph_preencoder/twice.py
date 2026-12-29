# Description:
# Operations chosen by the remaining error. The U-Net is trained without a block, then two operations of the type
# F(x) - x are added in front of it and it is trained once more.
#   1. first training: the frozen encoder, no block (as the arm `none` in train.py)
#   2. the choice: the gradient of the loss with respect to x' (three channels) on pictures left out of the training.
#      16 pictures: four networks, each trained on 12, gradients on the 4 left out. 2048: one network, 512 left out.
#      Every candidate is scored by its correlation with the gradient, the second one after the first is subtracted.
#   3. second training of the network from step 1 (all pictures) with the chosen operations, s_k = 0 at the start
# Arms: error, random, blur (the best two of x - blur), again (no operation), all (15 candidates).
#   python twice.py --jobs jobs.txt      every line: arm pictures seed lr block_lr folder

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from blocks import disc
from toy import make
from train import BATCH, STEPS, Network, augment, evaluate, fast_dilate, loss_function
from tuned import chosen

HERE = Path(__file__).parent
CANDIDATES = [(kind, k) for kind in ("opening", "closing", "dilation", "erosion", "blur") for k in (3, 5, 9)]
NAMES = {"opening": "x - otevření", "closing": "uzavření - x", "dilation": "dilatace - x", "erosion": "x - eroze", "blur": "x - rozostření"}


class Operations(nn.Module):
    """x' = x + sum of s_k * op_k(x) for a list of candidates (kind, size), everything is learned, s_k start at zero."""

    def __init__(self, operations: list[tuple[str, int]], out: int = 3):
        super().__init__()
        self.operations = operations
        self.weights = nn.ParameterList()
        for kind, k in operations:
            inside = disc(k)
            self.weights.append(nn.Parameter((inside == 0).float() / (inside == 0).sum() if kind == "blur" else inside))
        self.s = nn.Parameter(torch.zeros(out, len(operations)))

    def maps(self, x: Tensor) -> Tensor:
        erode = lambda v, w: -fast_dilate(-v, w.flip(0, 1))
        maps = []
        for (kind, k), w in zip(self.operations, self.weights):
            if kind == "opening":
                maps.append(x - fast_dilate(erode(x, w), w))
            elif kind == "closing":
                maps.append(erode(fast_dilate(x, w), w) - x)
            elif kind == "dilation":
                maps.append(fast_dilate(x, w) - x)
            elif kind == "erosion":
                maps.append(x - erode(x, w))
            else:
                maps.append(x - F.conv2d(F.pad(x, [k // 2] * 4, mode="replicate"), w[None, None]))
        return torch.cat(maps, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        return x + torch.einsum("ok,bkhw->bohw", self.s, self.maps(x))


def fit(net: Network, x: Tensor, y: Tensor, seed: int, lr: float, block_lr: float) -> None:
    """The same training as in train.py with the frozen encoder."""
    groups = [{"params": [p for n, p in net.unet.named_parameters() if not n.startswith("encoder")], "lr": lr}]
    if net.block is not None:
        groups.append({"params": net.block.parameters(), "lr": block_lr})
    optimizer = torch.optim.Adam(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=STEPS, pct_start=0.1)
    torch.manual_seed(seed)
    net.train()
    for _ in range(STEPS):
        index = torch.randint(0, len(x), (BATCH,)).cuda()
        a, b = augment(x[index], y[index])
        loss = loss_function(net(a), b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()


def new_network(seed: int) -> Network:
    net = Network("none", True, seed).cuda()
    net.unet.to(memory_format=torch.channels_last)
    return net


def input_gradient(net: Network, x: Tensor, y: Tensor) -> Tensor:
    """Gradient of the loss with respect to x' [N, 3, H, W], the loss is computed for every picture separately."""
    net.eval()
    parts = []
    for a, b in zip(x.split(BATCH), y.split(BATCH)):
        changed = a.expand(-1, 3, -1, -1).clone().requires_grad_()
        logits = net.unet(((changed - net.mean) / net.std).contiguous(memory_format=torch.channels_last))
        sum(loss_function(logits[i:i + 1], b[i:i + 1]) for i in range(len(a))).backward()
        parts.append(changed.grad)
    return torch.cat(parts)


@torch.no_grad()
def choose(gradient: Tensor, x: Tensor, allowed: list[int], count: int = 2) -> tuple[list[int], list[list[float]]]:
    """Indices of the chosen candidates and the scores of all candidates in every round. The score is the correlation of
    the map with the gradient (three channels together), a constant change of brightness does not count."""
    block = Operations(CANDIDATES).cuda()
    maps = torch.cat([block.maps(part).cpu() for part in x.split(BATCH)]).movedim(1, 0).flatten(1).double()  # on the CPU, 2 GB
    maps -= maps.mean(1, keepdim=True)
    g = gradient.cpu().movedim(1, 0).flatten(1).double()
    g -= g.mean(1, keepdim=True)
    size, picked, scores = maps.norm(dim=1), [], []
    for _ in range(count):
        left = maps.norm(dim=1)
        score = (maps @ g.T).square().sum(1).sqrt() / left.clamp(min=1e-12) / g.norm()
        score[left < 1e-3 * size] = 0  # nothing is left after the subtraction
        scores.append(score.tolist())
        best = max((i for i in allowed if i not in picked), key=lambda i: score[i].item())
        picked.append(best)
        unit = maps[best] / maps[best].norm()
        maps = maps - (maps @ unit)[:, None] * unit[None]
    return picked, scores


def first_training(pictures: int, seed: int) -> tuple[dict, dict]:
    """Weights after the first training and the choices, computed once and kept in results/stage1."""
    file = HERE / f"results/stage1/{pictures}_{seed}.pt"
    if not file.with_suffix(".json").exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        lr = chosen()["none", 1, pictures][0]
        x, y = (part.cuda() for part in make(pictures, 1000 + seed))
        net = new_network(seed)
        fit(net, x, y, seed, lr, 0)
        torch.save(net.state_dict(), file)
        parts, order = [], torch.arange(pictures).chunk(4)
        for left_out in order[:4 if pictures == 16 else 1]:
            kept = torch.ones(pictures, dtype=torch.bool)
            kept[left_out] = False
            helper = new_network(seed)
            fit(helper, x[kept.cuda()], y[kept.cuda()], seed, lr, 0)
            parts.append((input_gradient(helper, x[left_out.cuda()], y[left_out.cuda()]), x[left_out.cuda()]))
        gradient, seen = (torch.cat(v) for v in zip(*parts))
        everything, blurs = list(range(len(CANDIDATES))), [i for i, c in enumerate(CANDIDATES) if c[0] == "blur"]
        picked, scores = choose(gradient, seen, everything)
        same = x[:len(seen)]
        info = {"error": picked, "scores": scores, "blur": choose(gradient, seen, blurs)[0],
                "random": np.random.default_rng(seed).choice(len(CANDIDATES), 2, replace=False).tolist(),
                "error_from_training_pictures": choose(input_gradient(net, same, y[:len(seen)]), same, everything)[0]}
        file.with_suffix(".json").write_text(json.dumps(info) + "\n")
    return torch.load(file), json.loads(file.with_suffix(".json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    tests = {}
    for line in Path(args.jobs).read_text().splitlines()[args.part::args.parts]:
        arm, pictures, seed, lr, block_lr, folder = line.split()
        out = HERE / "results" / folder / f"{arm}_1_{pictures}_{seed}_{lr}_{block_lr}.json"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        kind = (128, 20_000) if folder.startswith("tune") else (256, 10_000)
        if kind not in tests:
            tests[kind] = tuple(part.cuda() for part in make(*kind))
        start = time.time()
        state, info = first_training(int(pictures), int(seed))
        if arm == "stage1":  # only the first training and the choice
            print("stage1", pictures, seed, info["error"], flush=True)
            continue
        net = new_network(int(seed))
        net.load_state_dict(state)
        before = evaluate(net, *tests[kind])["dice"]
        picked = {"again": [], "all": list(range(len(CANDIDATES)))}.get(arm, info.get(arm))
        if picked:
            net.block = Operations([CANDIDATES[i] for i in picked]).cuda()
        x, y = (part.cuda() for part in make(int(pictures), 1000 + int(seed)))
        fit(net, x, y, 500 + int(seed), float(lr), float(block_lr))  # other batches than in the first training
        result = {"arm": arm, "frozen": 1, "pictures": int(pictures), "seed": int(seed), "lr": float(lr), "block_lr": float(block_lr),
                  "before": before, **evaluate(net, *tests[kind]), "operations": picked,
                  "s": net.block.s.tolist() if picked else [], "seconds": round(time.time() - start, 1),
                  "parameters": sum(p.numel() for p in net.block.parameters()) if picked else 0}
        if not folder.startswith("tune"):
            torch.save(net.state_dict(), out.with_suffix(".pt"))
        out.write_text(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
