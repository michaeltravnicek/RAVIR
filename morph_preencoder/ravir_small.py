# The pre-encoder in front of a primitive network on RAVIR: a small U-Net with ordinary convolutions (ConvolutionalBlock, widths 16 to 128), from
# scratch, no pretrained weights anywhere. One split, fold 1 left out, 512 x 512, a fixed number of epochs, no choice of the best one.
#   python ravir_small.py --jobs results/jobs_small.txt --part 0 --parts 2        every line: variant seed
#   --crop: random crops 512 x 512 of the original pictures 768 x 768 instead of whole pictures reduced to 512 x 512, answers from the whole 768 x 768
#   --all: trains on all 18 pictures of train_cv and answers the 4 pictures of own_test, which were never used for training or for a choice
# Variants: none0, morph4, conv4 (no auxiliary output), morph4+aux, and +thin, +hint after +aux (ravir_hint.py)
#   +hint+band: the hint is not the mask but a band around the vessels, "look here". It is made hard to turn back to the mask: its half width
#   changes from 3 to 8 pixels along a vessel, it is moved by up to 2 pixels, 20 % of the squares 32 x 32 are missing and 10 % have a piece of
#   the band of the mirrored mask, where no vessel has to be. The map of the pre-encoder learns the band 5 pixels wide on each side.
#   +skip: the 32 maps of the pre-encoder go in the full resolution also to the last 1x1 layer (written as a second 1x1 layer whose answer is
#   added, the same as one layer on 16 + 32 maps), 96 weights from zero, so the network starts as the one without +skip
#   +zoom: the pictures are enlarged 1.5 times to 1152 x 1152, crops stay 512 x 512, the answer is brought back to 768 x 768; only with --crop
#   +pyramid: the 32 maps of the pre-encoder go also into the four smaller levels of the encoder (1/2, 1/4, 1/8, 1/16). Each map is reduced by the
#   maximum (dilation), the minimum (erosion) and the average, a 1x1 convolution from zero turns these 96 maps into the width of the level and they
#   are added to its input, so the network starts as the one without +pyramid
#   +atrous: as +pyramid, but the maps are reduced only by the average and then go through 3x3 convolutions with the distances 1, 2, 4 and 8 between
#   the points, so every level sees near and far surroundings at once (up to 128 pixels of the picture in the lowest level)
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

import ravir_aux as a
import ravir_deep as r
import ravir_hint as h
from morph_network import MorphUNet

WIDTHS, SIZE, BATCH, LR = (16, 32, 64, 128, 128), 512, 2, 1e-3
base, HELD = r.base, h.HELD


RADII, TARGET, MOVE, FALSE = range(3, 9), 5, 2, 0.1


def dilate(m: Tensor, radius: int) -> Tensor:
    """Dilation of [B, 1, H, W] of 0 and 1 by a disc."""
    y, x = torch.meshgrid(*[torch.arange(-radius, radius + 1, device=m.device)] * 2, indexing="ij")
    disc = (x * x + y * y <= radius * radius + 1).to(m.dtype)[None, None]
    return (F.conv2d(m, disc, padding=radius) > 0.5).to(m.dtype)


def band(m: Tensor, generator: torch.Generator) -> Tensor:
    b, _, height, width = m.shape
    random = lambda *shape: torch.rand(*shape, generator=generator, device=m.device)
    field = lambda c, n: F.interpolate(random(b, c, n, n), (height, width), mode="bilinear", align_corners=False)
    wide = torch.cat([dilate(m, r) for r in RADII], 1)
    wide = wide.gather(1, ((field(1, 9) * 1.6 - 0.3).clamp(0, 0.999) * len(RADII)).long())  # stretched, the average of neighbours is rarely near 0 or 1
    y, x = torch.meshgrid(torch.arange(height, device=m.device), torch.arange(width, device=m.device), indexing="ij")
    move = ((field(2, 9) * 3.2 - 1.6).clamp(-1, 1) * MOVE).round().long()
    y, x = (y + move[:, 0]).clamp(0, height - 1), (x + move[:, 1]).clamp(0, width - 1)
    wide = wide[torch.arange(b, device=m.device)[:, None, None], 0, y, x][:, None]
    squares = random(b, 1, -(-height // h.SQUARE), -(-width // h.SQUARE)).repeat_interleave(h.SQUARE, 2).repeat_interleave(h.SQUARE, 3)[..., :height, :width]
    return torch.where(squares < h.MISSING, torch.zeros_like(m), torch.where(squares > 1 - FALSE, torch.maximum(wide, wide.flip(3)), wide))


class Pyramid(nn.Module):
    """Maps [B, C, H, W] in the full resolution -> what is added to the inputs of the smaller levels of the U-Net."""

    def __init__(self, maps: int, widths: tuple[int, ...]):
        super().__init__()
        self.levels = nn.ModuleList(nn.Sequential(nn.BatchNorm2d(3 * maps, affine=False), nn.Conv2d(3 * maps, w, 1, bias=False)) for w in widths)
        for level in self.levels:
            nn.init.zeros_(level[1].weight)

    def forward(self, x: Tensor) -> list[Tensor]:
        return [level(torch.cat([F.max_pool2d(x, k), -F.max_pool2d(-x, k), F.avg_pool2d(x, k)], 1)) for level, k in zip(self.levels, (2, 4, 8, 16))]


class Atrous(nn.Module):
    """As Pyramid, with depthwise atrous convolutions on the reduced maps instead of the maximum and the minimum."""
    RATES = (1, 2, 4, 8)

    def __init__(self, maps: int, widths: tuple[int, ...]):
        super().__init__()
        self.around = nn.ModuleList(nn.ModuleList(nn.Sequential(nn.Conv2d(maps, maps, 3, padding=d, dilation=d, groups=maps, bias=False),
                                                                nn.BatchNorm2d(maps), nn.ReLU()) for d in self.RATES) for _ in widths)
        self.last = nn.ModuleList(nn.Conv2d(len(self.RATES) * maps, w, 1, bias=False) for w in widths)
        for last in self.last:
            nn.init.zeros_(last.weight)

    def forward(self, x: Tensor) -> list[Tensor]:
        out = []
        for around, last, k in zip(self.around, self.last, (2, 4, 8, 16)):
            small = F.avg_pool2d(x, k)
            out.append(last(torch.cat([a(small) for a in around], 1)))
        return out


def unet_with(unet: MorphUNet, x: Tensor, added: list[Tensor]) -> Tensor:
    """MorphUNet.forward(), only with something added to the inputs of the smaller levels."""
    skips = []
    for i, down in enumerate(unet.down):
        x = down(F.max_pool2d(x, 2) + added[i - 1] if i else x)
        skips.append(x)
    for skip, up in zip(skips[-2::-1], reversed(unet.up)):
        x = up(torch.cat([skip, F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)], 1))
    return unet.head(x)


class SmallNetwork(h.HintNetwork):
    def __init__(self, variant: str, steps: int):
        nn.Module.__init__(self)
        self.unet = MorphUNet(morphological=False, widths=WIDTHS)  # first, so it has the same beginning in every variant
        name, self.aux = variant.split("+")[0], "aux" in variant
        self.pre = None if name == "none0" else r.DeepPreEncoder(name[:-1], int(name[-1]), 1, out=1)
        if self.aux:
            self.pre.aux = nn.Conv2d(self.pre.last.in_channels, 1, 1)
            nn.init.constant_(self.pre.aux.bias, -2.0)
            self.pre.scale = nn.Parameter(torch.zeros(1))
        self.hint, self.thin, self.step, self.steps, self.mask, self.random, self.tree = "hint" in variant, "thin" in variant, 0, steps, None, None, False
        self.band, self.region = "band" in variant, None
        self.around = nn.Conv2d(self.pre.last.in_channels, 3, 1, bias=False) if "skip" in variant else None
        if self.around is not None:
            nn.init.zeros_(self.around.weight)
        self.pyramid = Pyramid(self.pre.last.in_channels, WIDTHS[:-1]) if "pyramid" in variant else None
        if "atrous" in variant:
            self.pyramid = Atrous(self.pre.last.in_channels, WIDTHS[:-1])
        h.HintNetwork.current = self

    def train(self, mode: bool = True):
        return nn.Module.train(self, mode)

    def features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if not self.band or self.pre is None or not self.training:
            return super().features(x)
        new, features = r.Network.features(self, x)
        z = self.pre.aux(features)
        a.AuxNetwork.latest, self.region = z, dilate(self.mask, TARGET)[:, 0]
        p, share = z.sigmoid(), self.share()
        if share:
            if self.random is None:
                self.random = torch.Generator(x.device).manual_seed(base.training.SEED)
            p = share * band(self.mask, self.random) + (1 - share) * p
        return new + 0.22 * self.pre.scale * (p - p.mean((2, 3), keepdim=True)), features

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            self.mask, h.HintNetwork.weight = x[:, 1:2], x[:, 2]
        x, maps = x[:, :1], None
        if self.pre is not None:
            x, maps = (self.features if self.aux else lambda v: r.Network.features(self, v))(x)
        self.step += self.training
        x = (x - 0.45) / 0.22
        out = self.unet(x) if self.pyramid is None or maps is None else unet_with(self.unet, x, self.pyramid(maps))
        return out if self.around is None or maps is None else out + self.around(maps)  # without the pre-encoder there is no shortcut either


def predict(net, held) -> np.ndarray:
    net.eval()
    return np.stack([base.predict(net, held[i][0][None].cuda(), (768, 768))[1] for i in range(len(held))]).astype(np.float16)


def run(variant: str, seed: int, epochs: int, out: Path, crop: bool = False, everything: bool = False) -> None:
    start = time.time()
    zoom = "zoom" in variant
    assert crop or not zoom, "+zoom needs --crop"
    config = base.TrainingConfig(encoder="conv_unet", image_size=1152 if zoom else 768 if crop else SIZE, crop_size=SIZE if crop else 0, batch_size=BATCH, learning_rate=LR)
    train = base.SampleDataset(base.DATA, config.image_size, base.train_transform(config))
    data, places = (base.DATA.parent / "own_test", range(4)) if everything else (base.DATA, sorted(HELD))
    h.HELD = set() if everything else HELD  # WithMask adds the masks only to pictures outside of it
    held = r.WithMaps(base.SampleDataset(data, config.image_size, base.val_transform(config)), places, False)
    ids = [i for i in range(len(train)) if i not in h.HELD]
    steps = epochs * (len(ids) // BATCH)
    base.training.SEED = seed
    base.set_seed()
    net = SmallNetwork(variant, steps).cuda()
    groups = [{"params": net.unet.parameters(), "lr": LR}]
    if net.pre is not None:
        groups += (a.groups if net.aux else a.usual_groups)(nn.ModuleList([net.pre]), LR)
    if net.around is not None:
        groups.append({"params": net.around.parameters(), "lr": LR})
    if net.pyramid is not None:
        groups.append({"params": net.pyramid.parameters(), "lr": LR})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g["lr"] for g in groups], pct_start=0.1, total_steps=steps)
    loss_function = h.make_loss("usual") if net.aux else a.usual_loss("usual")
    base.set_seed()  # the same order of pictures and augmentations in every variant
    loader = DataLoader(h.WithMask(train, ids, False), batch_size=BATCH, shuffle=True, num_workers=3, worker_init_fn=base.training.seed_worker, persistent_workers=True)
    losses, scales = [], []
    net.train()
    for epoch in range(epochs):
        total = 0.0
        for images, masks in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(images.cuda())
            loss = loss_function(logits.float(), masks.cuda().long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() / len(loader)
        losses.append(round(total, 4))
        scales.append(round(float(net.pre.scale), 4) if net.aux else None)
    p = {"prob": predict(net, held)}
    if net.pre is not None:  # the finished network without the map, and without the whole pre-encoder
        if net.aux:
            s = net.pre.scale.data.clone()
            net.pre.scale.data.zero_()
            p["nomap"] = predict(net, held)
            net.pre.scale.data.copy_(s)
        pre, net.pre, aux, net.aux = net.pre, None, net.aux, False
        p["nopre"] = predict(net, held)
        net.pre, net.aux = pre, aux
    np.savez_compressed(out.with_suffix(".npz"), index=list(places), **p)
    torch.save(net.state_dict(), out.with_suffix(".pt"))
    masks = [np.asarray(m) for m in base.SampleDataset(data, 768, base.val_transform(base.TrainingConfig(image_size=768))).masks]
    masks = [masks[i] for i in places]
    result = {"variant": variant, "seed": seed, "epochs": epochs, "crop": crop, "all": everything, "trained_on": len(ids), **{k: base.summary(v.astype(np.float32), masks) for k, v in p.items()}, "losses": losses, "scales": scales,
              "parameters": sum(q.numel() for q in net.parameters()), "minutes": round((time.time() - start) / 60, 2), "gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    out.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("losses", "scales")}), "last loss", losses[-1], "s", scales[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--folder", default="ravir_small")
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for line in Path(args.jobs).read_text().splitlines()[args.part::args.parts]:
        variant, seed = line.split()
        out = r.HERE / "results" / args.folder / f"{variant}_{seed}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            run(variant, int(seed), args.epochs, out, args.crop, args.all)
