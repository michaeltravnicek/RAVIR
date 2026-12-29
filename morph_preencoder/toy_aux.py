# The auxiliary output of the pre-encoder on the generated pictures. A 1x1 layer on the features of the pre-encoder gives its own answer
# (background, small bright, small dark object) with its own loss against the mask, the same loss as the network has.
#   +aux       its two maps are also added to the picture: x' = x + 0.22 * (last(h) + mix(maps - mean)), mix from zero
#   +auxloss   only the loss, the picture for the U-Net is made as before
# The training is run() of deep.py, so morph4 and conv4 from results/final4 are the comparison.
#   python toy_aux.py --jobs results/jobs_aux_tune.txt --part 0 --parts 2       every line: variant block_lr seed folder
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import deep
from objects import count

WEIGHT = 0.5
usual_loss = deep.loss_function


class AuxPreEncoder(nn.Module):
    """The usual pre-encoder with the additional output, used in its place."""

    def __init__(self, pre: deep.DeepPreEncoder, add: bool):
        super().__init__()
        self.pre, self.aux = pre, nn.Conv2d(pre.last.in_channels, 3, 1)
        self.mix = nn.Conv2d(2, pre.last.out_channels, 1, bias=False) if add else None
        nn.init.constant_(self.aux.bias[1:], -3.0)
        if add:
            nn.init.zeros_(self.mix.weight)
        self.logits = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        new, h = self.pre(x)
        self.logits = self.aux(h)
        if self.mix is not None:
            maps = self.logits.softmax(1)[:, 1:]
            new = new + 0.22 * self.mix(maps - maps.mean((2, 3), keepdim=True))
        return new, h


class AuxNetwork(deep.DeepNetwork):
    current = None

    def __init__(self, variant: str, seed: int):
        super().__init__(variant, seed)
        if "aux" in variant:
            self.pre = AuxPreEncoder(self.pre, variant.endswith("+aux"))
        AuxNetwork.current = self


def loss(logits: Tensor, y: Tensor) -> Tensor:
    pre = AuxNetwork.current.pre
    own = WEIGHT * usual_loss(pre.logits.float(), y) if isinstance(pre, AuxPreEncoder) else 0.0
    return usual_loss(logits, y) + own


@torch.no_grad()
def answers(net: nn.Module, x: Tensor) -> tuple[Tensor, Tensor | None]:
    net.eval()
    whole, own = [], []
    for part in x.split(deep.BATCH):
        whole.append(net(part).argmax(1))
        if isinstance(net.pre, AuxPreEncoder):
            own.append(net.pre.logits.argmax(1))
    return torch.cat(whole), torch.cat(own) if own else None


def score(found: Tensor, y: Tensor) -> dict:
    dice = np.mean([2 * ((found == c) & (y == c)).sum().item() / ((found == c).sum() + (y == c).sum()).item() for c in (1, 2)])
    hit, total, false = np.sum([count(a, b) for a, b in zip(found.cpu().numpy(), y.cpu().numpy())], axis=0)
    return {"dice": float(dice), "found": hit / total, "false": false / len(y)}


deep.DeepNetwork, deep.loss_function = AuxNetwork, loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--steps", type=int, default=deep.STEPS)
    args = parser.parse_args()
    tests = {}
    for line in Path(args.jobs).read_text().splitlines()[args.part::args.parts]:
        variant, block_lr, seed, folder = line.split()
        out = deep.HERE / "results" / folder / f"{variant}_{seed}_{block_lr}.json"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        kind = "tune" if "tune" in folder else "final"
        if kind not in tests:
            tests[kind] = deep.data(*deep.TESTS[kind], tree=False)
        x, y = tests[kind]
        net, result = deep.run(variant, False, 16, int(seed), 0.03, float(block_lr), (x, y), args.steps)
        whole, own = answers(net, x)
        result |= {"objects": score(whole, y), "own": score(own, y) if own is not None else None}
        if net.pre is not None and isinstance(net.pre, AuxPreEncoder) and net.pre.mix is not None:
            result["mix"] = net.pre.mix.weight[:, :, 0, 0].tolist()
        if kind == "final":  # only the small pre-encoder, the disk is nearly full
            torch.save(net.pre.state_dict(), out.with_suffix(".pt"))
            if seed == "0":
                torch.save(net.state_dict(), out.with_name(out.stem + "_whole.pt"))
        out.write_text(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
