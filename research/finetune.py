# Description:
# One experiment of the morphology research: the fine-tuned SLOctolyzer models of cv_runs/6_sloctolyzer are trained
# further with a morphological change, for a fixed number of epochs (no choice of the best epoch, so validation images do
# not influence anything). Every change has a comparison: the same place, size and training without morphology.
#   python research/finetune.py --arm none                       # only the longer training
#   python research/finetune.py --arm head_morph / head_conv      # two blocks before the last layer, full resolution
#   python research/finetune.py --arm skip_morph / skip_conv      # a block in every skip connection
#   python research/finetune.py --arm input_morph / input_conv    # learned top-hats added to the input image
#   python research/finetune.py --arm input_choice / input_gated  # choice of the operation in every pixel, at the input
#   python research/finetune.py --arm pool_morph / pool_conv      # the first pooling gets learned structuring elements
#   python research/finetune.py --arm geo_morph / geo_conv        # artery and vein spread along the vessels
#   python research/finetune.py --arm none --loss boundary        # the errors near the vessel borders count more
#   python research/finetune.py --arm marker_morph / marker_conv / marker_local   # markers of arteries and veins spread along the
#                                                 vessels by dilation / by a weighted mean / the same head without spreading
#   python research/finetune.py --arm trace_morph / trace_conv   # the same, but it spreads from places where the network is certain
#   ... --loss soft       soft labels: a pixel on the border belongs partly to both classes
#   ... --loss skeleton   Skeleton Recall loss (Kirchhoff et al. 2024): missed centre lines count more
#   ... --loss shape      the network also learns the distance from the border and the thickness of the vessel
# Fold k continues from fold k, so no network ever learns from its validation images.
# Results: research/results/<name>.json, probabilities for ensembles: research/cache/<name>.npz (not in git)

import json
import sys
import time
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize
from sklearn.model_selection import KFold
from torch import Tensor, nn
from torch.utils.data import Subset

from dataset import SampleDataset
from evaluation import class_dice, mean_dice, predict, swapped_share, vote_segments
from losses import SegmentationLoss
from morph_network import (ChoiceBlock, ConvolutionalBlock, MorphologicalBlock, StructuringElement, _Dilation,
                           parameter_groups)
import training
from slo_network import SLOUnet
from training import TrainingConfig, make_loader, set_seed, train_transform, val_transform

START = ROOT / "cv_runs/6_sloctolyzer"
DATA = ROOT / "RAVIR Dataset/train_cv"
SKIP_CHANNELS = (64, 256, 512, 1024)


class Adapter(nn.Module):
    """x + small network(x, extra); its last layer starts at zero, so the training starts from the pretrained network."""

    def __init__(self, block, channels: int, width: int, extra: int = 0, blocks: int = 1):
        super().__init__()
        self.body = nn.Sequential(*(block(channels + extra if i == 0 else width, width) for i in range(blocks)))
        self.out = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor, extra: Tensor | None = None) -> Tensor:
        return x + self.out(F.relu(self.body(x if extra is None else torch.cat([x, extra], dim=1))))


class MorphologicalPooling(nn.Module):
    """Dilation by a learned 3x3 element, then every second pixel. It starts flat = the original max pooling 3x3."""

    def __init__(self, channels: int):
        super().__init__()
        self.element = StructuringElement(channels, 3)
        nn.init.zeros_(self.element.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.element.dilate(x)[..., ::2, ::2]


class ConvolutionalPooling(nn.Module):
    """The comparison: max pooling + a depthwise 3x3 convolution of the same size, which starts at zero."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x: Tensor) -> Tensor:
        return F.max_pool2d(x, 3, 2, 1) + self.conv(x)


class GeodesicSpreading(nn.Module):
    """Evidence for artery and vein spreads from the certain places along the vessel: repeated dilation limited by the
    probability of a vessel, m = min(dilation(m), vessel) (reconstruction by dilation). The learned element is the
    price of every step. The comparison spreads by a weighted mean over the neighbours in the vessel instead.
    limited: the price cannot be positive and staying in the place is free. Without it the price sometimes became positive,
    both classes grew in every step up to the maximum, their difference and all gradients were zero for ever."""

    def __init__(self, morphological: bool, steps: int = 40, limited: bool = False):
        super().__init__()
        self.morphological, self.steps, self.limited = morphological, steps, limited
        axis = torch.arange(3) - 1
        distance = torch.sqrt((axis[:, None] ** 2 + axis[None] ** 2).float())
        self.price = nn.Parameter(-0.01 * distance.repeat(2, 1, 1) if morphological else -distance.repeat(2, 1, 1))
        self.gain = nn.Parameter(torch.zeros(2))  # it starts without any effect

    def forward(self, logits: Tensor) -> Tensor:
        p = logits.float().softmax(1)
        difference = p[:, 1:2] - p[:, 2:3]
        m = self.spread(torch.cat([difference, -difference], dim=1).clamp(min=0), 1 - p[:, :1])
        change = 20 * (m[:, :1] - m[:, 1:])  # 20: the gain learns faster
        return logits + torch.cat([torch.zeros_like(change), change * self.gain[0], -change * self.gain[1]], dim=1)

    def spread(self, m: Tensor, vessel: Tensor) -> Tensor:
        """Markers [N, 2, H, W] and where they may spread [N, 1, H, W], both 0 to 1."""
        price = self.price
        if self.limited:
            moves = torch.ones_like(price)
            moves[:, 1, 1] = 0
            price = -price.abs() * moves
        if not self.morphological:
            g = self.price.flatten(1).softmax(1).view(2, 1, 3, 3)
            both = vessel.expand(-1, 2, -1, -1)
            weight = vessel / (F.conv2d(both, g, padding=1, groups=2) + 1e-3)
        for _ in range(self.steps):
            if self.morphological:
                m = torch.minimum(_Dilation.apply(m, price), vessel)
            else:
                m = weight.clamp(max=1) * F.conv2d(m, g, padding=1, groups=2)
        return m


class MarkerHead(nn.Module):
    """From the last features it finds places where the class is certain (markers), spreads them along the vessels found by
    the network and adds the result to its answer. With own=False the markers are the certainty of the network. Tested
    first in morph_inception/spreading.py. The spreading runs in a quarter of the resolution, `steps` then reach
    4 * steps pixels."""

    def __init__(self, kind: str, own: bool = True, channels: int = 16, steps: int = 100, scale: int = 4):
        super().__init__()
        self.scale = scale
        self.head = nn.Sequential(nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 2, 1)) if own else None
        self.geo = GeodesicSpreading(kind != "conv", 0 if kind == "local" else steps, limited=kind != "conv")
        self.geo.gain.requires_grad_(False)
        self.weight = nn.Parameter(torch.zeros(1))  # it starts without any effect

    def forward(self, logits: Tensor, features: Tensor) -> Tensor:
        p = logits.float().softmax(1)
        if self.head is None:
            difference = p[:, 1:2] - p[:, 2:3]
            markers = torch.cat([difference, -difference], dim=1).clamp(min=0)
        else:
            markers = (self.head(features).float() - 2).sigmoid()
        markers, vessel = F.max_pool2d(markers, self.scale), F.max_pool2d(1 - p[:, :1], self.scale)
        m = self.geo.spread(torch.minimum(markers, vessel), vessel)
        self.pictures = (markers.detach(), vessel.detach(), m.detach())
        m = F.interpolate(m, scale_factor=self.scale, mode="bilinear", align_corners=False)
        change = 20 * self.weight * (m[:, :1] - m[:, 1:])  # 20: the weight learns faster
        return logits + torch.cat([torch.zeros_like(change), change, -change], dim=1)


class AdaptedSLO(nn.Module):
    def __init__(self, arm: str, extra_outputs: int = 0):
        super().__init__()
        self.slo = SLOUnet(pretrained=False)
        self.extra = nn.Conv2d(16, extra_outputs, 3, padding=1) if extra_outputs else None  # only for the training
        self.place, _, kind = arm.partition("_")
        block = {"morph": MorphologicalBlock, "conv": ConvolutionalBlock, "choice": ChoiceBlock,
                 "gated": partial(ChoiceBlock, morphological=False)}.get(kind)
        self.adapters = nn.ModuleList()
        if self.place == "head":
            self.adapters.append(Adapter(block, 16, 32, extra=1, blocks=2))
        elif self.place == "skip":
            self.adapters.extend(Adapter(block, c, 64) for c in SKIP_CHANNELS)
        elif self.place == "input":
            self.adapters.append(Adapter(block, 1, 32, blocks=2))
        elif self.place == "pool":
            self.slo.net.encoder.maxpool = nn.Identity()  # replaced by the hook below
            self.adapters.append((MorphologicalPooling if kind == "morph" else ConvolutionalPooling)(64))
            self.slo.net.encoder.maxpool.register_forward_hook(lambda m, i, o: self.adapters[0](o))
        elif self.place == "geo":
            self.adapters.append(GeodesicSpreading(kind == "morph"))
        elif self.place in ("marker", "trace"):
            self.adapters.append(MarkerHead(kind, own=self.place == "marker"))
        elif self.place != "none":
            raise SystemExit(f"unknown arm {arm}")

    def train(self, mode: bool = True):
        super().train(mode)
        self.slo.train(mode)  # its batch normalisation stays pretrained
        return self

    def forward(self, x: Tensor) -> Tensor:
        gray = (x[:, :1] * 0.229 + 0.485 - 0.5) / 0.5  # as in SLOUnet
        net = self.slo.net
        features = net.encoder(self.adapters[0](gray) if self.place == "input" else gray)
        if self.place == "skip":  # features: input, 1/2, 1/4, 1/8, 1/16, 1/32
            features = [features[0], *(a(f) for a, f in zip(self.adapters, features[1:5])), features[5]]
        decoded = net.decoder(features)
        if self.place == "head":
            decoded = self.adapters[0](decoded, gray)
        logits = net.segmentation_head(decoded)
        if self.place == "geo":
            logits = self.adapters[0](logits)
        if self.place in ("marker", "trace"):
            logits = self.adapters[0](logits, decoded)
        return torch.cat([logits, self.extra(decoded)], dim=1) if self.extra and self.training else logits


def morphological_gradient(mask: Tensor, radius: int) -> Tensor:
    """1 = pixel within `radius` of a border between two classes, mask [B, H, W] -> [B, H, W]."""
    m, k = mask[:, None].float(), 2 * radius + 1
    return (F.max_pool2d(m, k, 1, radius) != -F.max_pool2d(-m, k, 1, radius))[:, 0].float()


class BoundaryLoss(nn.Module):
    """The usual loss + cross-entropy only around the borders, found by the morphological gradient of the mask."""

    def __init__(self, base: nn.Module, weight: float = 1.0, radius: int = 2):
        super().__init__()
        self.base, self.weight, self.radius = base, weight, radius

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        near = morphological_gradient(target, self.radius)
        ce = F.cross_entropy(logits, target, reduction="none")
        return self.base(logits, target) + self.weight * (ce * near).sum() / near.sum().clamp(min=1)


class SoftLabelLoss(nn.Module):
    """The usual loss, but cross-entropy against masks blurred by a narrow Gaussian: the exact border is uncertain, two
    masks of the same picture in RAVIR differ there."""

    def __init__(self, base: nn.Module, sigma: float = 1.0):
        super().__init__()
        self.base = base
        g = torch.exp(-torch.arange(-3, 4) ** 2 / (2 * sigma ** 2))
        self.g = (g[:, None] * g[None] / g.sum() ** 2)[None, None].cuda()

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        onehot = F.one_hot(target, 3).permute(0, 3, 1, 2).float()
        soft = F.conv2d(F.pad(onehot, (3, 3, 3, 3), mode="replicate"), self.g.expand(3, 1, 7, 7), groups=3)
        return self.base(logits, target) - F.cross_entropy(logits, target) + F.cross_entropy(logits, soft)


class SkeletonRecallLoss(nn.Module):
    """The usual loss + share of the GT centre lines (widened to 3 px, artery and vein separately) which is missed."""

    def __init__(self, base: nn.Module, weight: float = 1.0):
        super().__init__()
        self.base, self.weight = base, weight

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        mask = target[0].cpu().numpy()  # batch of one image
        line = cv2.dilate(skeletonize(mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) * (mask > 0)
        prob, line, recall = logits.softmax(1)[0], torch.from_numpy(line).to(logits.device), 0
        for c in (1, 2):
            s = (line > 0) & (target[0] == c)
            recall = recall + prob[c][s].sum() / s.sum().clamp(min=1) / 2
        return self.base(logits, target) + self.weight * (1 - recall)


class ShapeLoss(nn.Module):
    """The usual loss + two more outputs: exp(-distance from the vessel border / 3 px), inside and outside, and the
    thickness of the vessel (from the distance transform at its centre line, relative to 30 px, 0 in the background)."""

    def __init__(self, base: nn.Module, weight: float = 1.0):
        super().__init__()
        self.base, self.weight = base, weight

    @staticmethod
    def targets(vessel: np.ndarray) -> np.ndarray:
        inside, outside = (cv2.distanceTransform(v.astype(np.uint8), cv2.DIST_L2, 5) for v in (vessel, ~vessel))
        line = skeletonize(vessel)
        nearest = ndimage.distance_transform_edt(~line, return_distances=False, return_indices=True)
        thickness = np.where(vessel, 2 * inside[tuple(nearest)] / 30, 0) if line.any() else np.zeros_like(inside)
        return np.stack([np.exp(-(inside + outside - 1) / 3), thickness]).astype(np.float32)

    def forward(self, output: Tensor, target: Tensor) -> Tensor:
        goal = torch.from_numpy(self.targets(target[0].cpu().numpy() > 0)).to(output.device)
        return self.base(output[:, :3], target) + self.weight * F.l1_loss(output[0, 3:], goal) * 2


LOSSES = {"usual": lambda base: base, "boundary": BoundaryLoss, "soft": SoftLabelLoss, "skeleton": SkeletonRecallLoss,
          "shape": ShapeLoss}


def make_loss(name: str) -> nn.Module:
    return LOSSES[name](SegmentationLoss(1.0, 0.2))


def summary(probabilities, masks) -> dict[str, float]:
    rows = []
    for p, gt in zip(probabilities, masks):
        final = vote_segments(p)
        rows.append((mean_dice(p.argmax(0), gt), mean_dice(final, gt), swapped_share(final, gt),
                     class_dice(final > 0, gt > 0, True)))
    return {k: round(float(v), 4) for k, v in zip(("plain", "voted", "swapped", "vessels"), np.mean(rows, axis=0))}


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--arm", default="none")
    parser.add_argument("--loss", default="usual")
    parser.add_argument("--name")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-5, help="of the pretrained network")
    parser.add_argument("--new-lr", type=float, default=1e-3, help="of the added blocks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    name = args.name or f"{args.arm}_{args.loss}"
    config = TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
    train_set = SampleDataset(DATA, 768, train_transform(config))
    val_set = SampleDataset(DATA, 768, val_transform(config))
    loss_function, split = make_loss(args.loss), list(KFold(5, shuffle=True, random_state=42).split(range(18)))
    probabilities, start, step_time = {}, time.time(), []
    for fold in args.folds:
        train_ids, val_ids = split[fold - 1]
        training.SEED = args.seed  # the split into folds stays the same
        set_seed()
        net = AdaptedSLO(args.arm, extra_outputs=2 if args.loss == "shape" else 0)
        net.slo.load_state_dict(torch.load(START / f"fold{fold}.pt", map_location="cpu"))
        net.cuda()
        groups = [{"params": net.slo.parameters(), "lr": args.lr}]
        if net.extra is not None:
            groups.append({"params": net.extra.parameters(), "lr": args.new_lr})
        if len(net.adapters):
            groups += parameter_groups(net.adapters, args.new_lr)
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
        loader = make_loader(Subset(train_set, train_ids), config, shuffle=True)
        steps = args.epochs * -(-len(loader) // 2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], total_steps=steps,
                                                       pct_start=0.1)
        for epoch in range(args.epochs):
            net.train()
            total, t = 0.0, time.time()
            for i, (images, masks) in enumerate(loader, start=1):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(images.cuda())
                loss = loss_function(logits.float(), masks.cuda())
                (loss / 2).backward()
                if i % 2 == 0 or i == len(loader):
                    optimizer.step()
                    optimizer.zero_grad()
                    schedule.step()
                total += loss.item() / len(loader)
            step_time.append(time.time() - t)
            if epoch % 5 == 4:
                print(f"fold {fold} epoch {epoch + 1} loss {total:.3f} {step_time[-1]:.1f} s", flush=True)
        for i in val_ids:
            probabilities[int(i)] = predict(net, val_set[i][0][None].cuda(), (768, 768))[1]
        result = summary([probabilities[int(i)] for i in val_ids], [val_set.masks[i] for i in val_ids])
        print(f"RESULT {name} fold {fold} {result}", flush=True)
        if args.save:
            folder = ROOT / "research/models" / name
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), folder / f"fold{fold}.pt")
        del net, optimizer
        torch.cuda.empty_cache()

    ids = sorted(probabilities)
    p, masks = np.stack([probabilities[i] for i in ids]), [val_set.masks[i] for i in ids]
    for folder in ("cache", "results"):
        (ROOT / "research" / folder).mkdir(exist_ok=True)
    np.savez(ROOT / f"research/cache/{name}.npz", index=ids, prob=p.astype(np.float16))
    base = np.load(ROOT / "research/cache/base.npz")
    out = {"args": vars(args), "alone": summary(p, masks), "with_ours": summary((p + base["ours"][ids]) / 2, masks),
           "reference_alone": summary(base["slo"][ids], masks),
           "reference_with_ours": summary((base["slo"][ids] + base["ours"][ids]) / 2, masks),
           "minutes": round((time.time() - start) / 60, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    (ROOT / f"research/results/{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("RESULT", name, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
