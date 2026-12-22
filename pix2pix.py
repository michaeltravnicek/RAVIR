"""pix2pix: maska cév -> IR snímek sítnice (RAVIR), trénink na Macu přes MPS.

  python pix2pix.py train --iters 6000            # trénink, výstupy v runs/pix2pix/
  python pix2pix.py generate --ckpt runs/pix2pix/G_last.pt \
         --masks "RAVIR Dataset/train_ffd/masks" --out "RAVIR Dataset/train_gan"

Trénuje se na náhodných výřezech (default 256 px), generuje se v plném rozlišení 768x768.
Posledních VAL_N snímků (podle jména) se netrénuje - slouží k vizuální kontrole.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from ffd_augment import ffd

ROOT = Path(__file__).parent / "RAVIR Dataset" / "train"
VAL_N = 3
MASK_VALUES = (0, 128, 255)


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- data
def mask_to_onehot(m):
    return np.stack([(m == v) for v in MASK_VALUES]).astype(np.float32)


def load_pairs():
    names = sorted(p.name for p in (ROOT / "training_images").glob("*.png"))
    pairs = [(n, cv2.imread(str(ROOT / "training_images" / n), 0), cv2.imread(str(ROOT / "training_masks" / n), 0))
             for n in names]
    return pairs[:-VAL_N], pairs[-VAL_N:]


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, crop=256, length=10_000, p_ffd=0.7, disp=(8, 12)):
        self.pairs, self.crop, self.length, self.p_ffd, self.disp = pairs, crop, length, p_ffd, disp

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng()
        _, img, msk = self.pairs[rng.integers(len(self.pairs))]
        if rng.random() < self.p_ffd:
            img, msk = ffd(img, msk, max_disp=rng.uniform(*self.disp), rng=rng)
        if rng.random() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        h, w = img.shape
        y, x = rng.integers(0, h - self.crop + 1), rng.integers(0, w - self.crop + 1)
        img = img[y:y + self.crop, x:x + self.crop]
        msk = msk[y:y + self.crop, x:x + self.crop]
        a = torch.from_numpy(mask_to_onehot(msk))
        b = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)[None]
        return a, b


# ---------------------------------------------------------------- modely
class Down(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.InstanceNorm2d(cout, affine=True))
        layers.append(nn.LeakyReLU(0.2, True))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


def upsample(mode):
    if mode == "nearest":
        return nn.Upsample(scale_factor=2, mode="nearest")
    return nn.Upsample(scale_factor=2, mode=mode, align_corners=False)


class Up(nn.Module):
    # upsample + conv místo ConvTranspose -> méně šachovnicových artefaktů
    def __init__(self, cin, cout, dropout=False, mode="nearest"):
        super().__init__()
        layers = [upsample(mode), nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
                  nn.InstanceNorm2d(cout, affine=True), nn.ReLU(True)]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.f = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat([self.f(x), skip], 1)


class UNetG(nn.Module):
    """U-Net se 6 downsamply (256 -> 4, 768 -> 12)."""

    def __init__(self, cin=3, cout=1, ngf=64, upsample_mode="nearest"):
        super().__init__()
        m = upsample_mode
        c = [ngf, ngf * 2, ngf * 4, ngf * 8, ngf * 8, ngf * 8]
        self.downs = nn.ModuleList([Down(cin, c[0], norm=False)] + [Down(c[i - 1], c[i]) for i in range(1, 6)])
        self.ups = nn.ModuleList([
            Up(c[5], c[4], dropout=True, mode=m),
            Up(c[4] * 2, c[3], dropout=True, mode=m),
            Up(c[3] * 2, c[2], mode=m),
            Up(c[2] * 2, c[1], mode=m),
            Up(c[1] * 2, c[0], mode=m),
        ])
        self.out = nn.Sequential(upsample(m),
                                 nn.Conv2d(c[0] * 2, cout, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        x = skips.pop()
        for u in self.ups:
            x = u(x, skips.pop())
        return self.out(x)


class PatchD(nn.Module):
    """70x70 PatchGAN se spektrální normalizací."""

    def __init__(self, cin=4, ndf=64):
        super().__init__()
        sn = spectral_norm
        self.f = nn.Sequential(
            sn(nn.Conv2d(cin, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ndf, ndf * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1)), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, x):
        return self.f(x)


# ---------------------------------------------------------------- DiffAugment
def diff_augment(x, cutout=0.5, cutout_p=1.0):
    """x = cat(maska[3], obraz[1]). Geometrie stejně pro masku i obraz, barvy jen na obraz.

    cutout   – strana vymazaného čtverce jako zlomek strany výřezu
    cutout_p – pravděpodobnost cutoutu pro každý vzorek
    """
    b, _, h, w = x.shape
    dev = x.device
    # jas + kontrast jen na kanál obrazu
    img = x[:, 3:]
    img = img + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.4
    mean = img.mean(dim=[2, 3], keepdim=True)
    img = (img - mean) * (torch.rand(b, 1, 1, 1, device=dev) * 0.5 + 0.75) + mean
    x = torch.cat([x[:, :3], img], 1)
    # posun (až 1/8 obrazu), doplnění nulami
    s = h // 8
    pad = F.pad(x, (s, s, s, s))
    ty = torch.randint(0, 2 * s + 1, (b,)).tolist()
    tx = torch.randint(0, 2 * s + 1, (b,)).tolist()
    x = torch.stack([pad[i, :, ty[i]:ty[i] + h, tx[i]:tx[i] + w] for i in range(b)])
    # cutout
    ch, cw = int(h * cutout), int(w * cutout)
    cy = torch.randint(0, h - ch + 1, (b,)).tolist()
    cx = torch.randint(0, w - cw + 1, (b,)).tolist()
    use = (torch.rand(b) < cutout_p).tolist()
    m = torch.ones_like(x[:, :1])
    for i in range(b):
        if use[i] and ch > 0:
            m[i, :, cy[i]:cy[i] + ch, cx[i]:cx[i] + cw] = 0
    return x * m


# ---------------------------------------------------------------- trénink
@torch.no_grad()
def full_res(G, msk, dev):
    a = torch.from_numpy(mask_to_onehot(msk))[None].to(dev)
    out = G(a)[0, 0].clamp(-1, 1).cpu().numpy()
    return ((out + 1) * 127.5).round().astype(np.uint8)


@torch.no_grad()
def save_samples(G, val, dev, path):
    G.eval()
    rows, l1 = [], []
    for _, img, msk in val:
        fake = full_res(G, msk, dev)
        l1.append(np.abs(fake.astype(np.float32) - img).mean())
        rows.append(np.concatenate([msk, img, fake], 1))
    G.train()
    grid = np.concatenate(rows, 0)
    cv2.imwrite(str(path), cv2.resize(grid, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    return float(np.mean(l1))


def train(args):
    dev = device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, val = load_pairs()
    print(f"train {len(tr)} | val {[n for n, _, _ in val]} | device {dev}")

    ds = CropDataset(tr, crop=args.crop, length=args.iters * args.batch)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers,
                                     persistent_workers=args.workers > 0, drop_last=True)
    G, D = UNetG(upsample_mode=args.upsample).to(dev), PatchD().to(dev)
    aug = lambda x: diff_augment(x, args.cutout, args.cutout_p)  # noqa: E731
    oG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        oG.load_state_dict(ck["oG"]); oD.load_state_dict(ck["oD"]); start = ck["it"]
    mse = nn.MSELoss()  # LSGAN

    t0 = time.time()
    for it, (a, b) in enumerate(dl, start=start + 1):
        if it > args.iters:
            break
        a, b = a.to(dev), b.to(dev)
        fake = G(a)

        # D
        pr = D(aug(torch.cat([a, b], 1)))
        pf = D(aug(torch.cat([a, fake.detach()], 1)))
        lD = 0.5 * (mse(pr, torch.ones_like(pr)) + mse(pf, torch.zeros_like(pf)))
        oD.zero_grad(set_to_none=True); lD.backward(); oD.step()

        # G
        pf = D(aug(torch.cat([a, fake], 1)))
        lGan = mse(pf, torch.ones_like(pf))
        lL1 = F.l1_loss(fake, b)
        lG = lGan + args.l1 * lL1
        oG.zero_grad(set_to_none=True); lG.backward(); oG.step()

        if it % 50 == 0:
            print(f"it {it:6d} | D {lD.item():.3f} | G_gan {lGan.item():.3f} | L1 {lL1.item():.3f} "
                  f"| {(time.time() - t0) / 50:.2f}s/it", flush=True)
            t0 = time.time()
        if it % args.sample_every == 0 or it == args.iters:
            vl1 = save_samples(G, val, dev, out / f"sample_{it:06d}.png")
            print(f"  -> val L1 (0-255): {vl1:.1f}", flush=True)
            ck = {"G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(), "oD": oD.state_dict(), "it": it}
            torch.save(ck, out / "ckpt_last.pt")
            torch.save({"G": G.state_dict(), "upsample": args.upsample}, out / "G_last.pt")


def generate(args):
    dev = device()
    ck = torch.load(args.ckpt, map_location=dev)
    if "G" not in ck:  # starší formát (v1): čistý state_dict, nearest upsampling
        ck = {"G": ck, "upsample": "nearest"}
    G = UNetG(upsample_mode=ck["upsample"]).to(dev)
    G.load_state_dict(ck["G"])
    G.eval()
    oi, om = Path(args.out) / "images", Path(args.out) / "masks"
    oi.mkdir(parents=True, exist_ok=True); om.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.masks).glob("*.png"))
    for f in files:
        msk = cv2.imread(str(f), 0)
        cv2.imwrite(str(oi / f.name), full_res(G, msk, dev))
        cv2.imwrite(str(om / f.name), msk)
    print(f"vygenerováno {len(files)} snímků do {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--iters", type=int, default=6000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=256)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--l1", type=float, default=100.0)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--sample-every", type=int, default=500)
    t.add_argument("--out", default="runs/pix2pix")
    t.add_argument("--resume")
    t.add_argument("--upsample", default="nearest", choices=["nearest", "bilinear"])
    t.add_argument("--cutout", type=float, default=0.5, help="strana cutoutu jako zlomek výřezu (0 = vypnuto)")
    t.add_argument("--cutout-p", type=float, default=1.0)
    t.set_defaults(f=train)
    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--masks", required=True)
    g.add_argument("--out", required=True)
    g.set_defaults(f=generate)
    args = p.parse_args()
    args.f(args)
