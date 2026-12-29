# Description:
# One training on the toy: a block in front of a U-Net with a ResNet18 encoder pretrained on ImageNet.
#   python train.py --jobs jobs.txt        # every line: arm frozen(0/1) pictures seed lr block_lr folder
# The same seed gives the same pictures, the same start of the decoder and the same batches in every arm.

import argparse
import json
import sys
import time
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from blocks import PreEncoder, Shortcut
from morph_network import _Dilation  # compiled maximum, checked against blocks.dilate, 7 times faster
from toy import make

HERE = Path(__file__).parent
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
MEAN, STD = (torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
STEPS, BATCH = 1500, 16


def fast_dilate(x: Tensor, w: Tensor) -> Tensor:
    return _Dilation.apply(x, w[None])


class Network(nn.Module):
    def __init__(self, arm: str, frozen: bool, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.unet = smp.Unet("resnet18", encoder_weights=None, classes=3, decoder_channels=(128, 64, 32, 32, 16))
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.unet.encoder.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
        self.unet.encoder.requires_grad_(not frozen)
        arm, _, skip = arm.partition("+")  # morph_conv+skip = with the full resolution shortcut
        self.block = None if arm == "none" else PreEncoder(arm, fast_dilate)
        self.shortcut = Shortcut(0 if self.block is None else self.block.s.shape[1]) if skip else None
        self.register_buffer("mean", MEAN)
        self.register_buffer("std", STD)

    def train(self, mode: bool = True):
        super().train(mode)
        self.unet.encoder.eval()  # batch normalisation of the encoder stays pretrained
        return self

    def prepare(self, x: Tensor) -> Tensor:
        """What the pretrained network sees, before the normalisation."""
        return x.expand(-1, 3, -1, -1) if self.block is None else self.block(x)

    def forward(self, x: Tensor) -> Tensor:
        extra = 0.0 if self.shortcut is None else self.shortcut(x, None if self.block is None else self.block.maps(x))
        x = ((self.prepare(x) - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):  # only the U-Net, the block runs in full precision
            return self.unet(x).float() + extra


def loss_function(logits: Tensor, y: Tensor) -> Tensor:
    p, t = logits.softmax(1)[:, 1:], F.one_hot(y, 3).movedim(-1, 1)[:, 1:].float()
    dice = (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return F.cross_entropy(logits, y) + 1 - dice.mean()


def augment(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    k, flip = int(torch.randint(0, 4, ())), bool(torch.randint(0, 2, ()))
    x, y = x.rot90(k, (-2, -1)), y.rot90(k, (-2, -1))
    return (x.flip(-1), y.flip(-1)) if flip else (x, y)


@torch.no_grad()
def evaluate(net: Network, x: Tensor, y: Tensor) -> dict:
    net.eval()
    found = torch.cat([net(part).argmax(1) for part in x.split(BATCH)])
    dice = [2 * ((found == c) & (y == c)).sum().item() / max(1, ((found == c).sum() + (y == c).sum()).item()) for c in (1, 2)]
    return {"dice": sum(dice) / 2, "bright": dice[0], "dark": dice[1]}


def run(arm: str, frozen: bool, pictures: int, seed: int, lr: float, block_lr: float, test: tuple[Tensor, Tensor],
        steps: int = STEPS) -> tuple[Network, dict]:
    start = time.time()
    x, y = (part.cuda() for part in make(pictures, 1000 + seed))
    net = Network(arm, frozen, seed).cuda()
    net.unet.to(memory_format=torch.channels_last)
    groups = [{"params": [p for n, p in net.unet.named_parameters() if not n.startswith("encoder")], "lr": lr}]
    if not frozen:
        groups.append({"params": net.unet.encoder.parameters(), "lr": lr / 10})
    if net.shortcut is not None:
        groups[0]["params"] += list(net.shortcut.parameters())
    if net.block is not None:
        groups.append({"params": [p for p in net.block.parameters() if p.requires_grad], "lr": block_lr})
    optimizer = torch.optim.Adam(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    torch.manual_seed(seed)
    net.train()
    for step in range(steps):
        index = torch.randint(0, pictures, (BATCH,)).cuda()
        a, b = augment(x[index], y[index])
        loss = loss_function(net(a), b)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    result = {"arm": arm, "frozen": int(frozen), "pictures": pictures, "seed": seed, "lr": lr, "block_lr": block_lr,
              "steps": steps, "loss": loss.item(), **evaluate(net, *test),
              "parameters": sum(p.numel() for p in net.block.parameters() if p.requires_grad) if net.block else 0,
              "seconds": round(time.time() - start, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    return net, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    tests = {}
    for line in Path(args.jobs).read_text().splitlines()[args.part::args.parts]:
        arm, frozen, pictures, seed, lr, block_lr, folder = line.split()
        out = HERE / "results" / folder / f"{arm}_{frozen}_{pictures}_{seed}_{lr}_{block_lr}.json"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        # the tuning has other pictures than the final comparison
        kind = (128, 20_000) if folder.startswith("tune") else (256, 10_000)
        if kind not in tests:
            tests[kind] = tuple(part.cuda() for part in make(*kind))
        net, result = run(arm, frozen == "1", int(pictures), int(seed), float(lr), float(block_lr), tests[kind])
        if not folder.startswith("tune"):
            torch.save(net.state_dict(), out.with_suffix(".pt"))
        out.write_text(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
