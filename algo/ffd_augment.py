"""Free-form deformation (B-spline) augmentation for RAVIR.

`ffd_field` is also used by ../training.py, which makes a new random deformation in every epoch.

Usage:
  python algo/ffd_augment.py preview            # preview of several deformations -> ffd_preview.png
  python algo/ffd_augment.py generate -n 5      # makes 5 variants of every training image
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent / "RAVIR Dataset" / "train"


def ffd_field(shape, grid=(6, 6), max_disp=20.0, rng=None):
    """Dense displacement field (dy, dx) from a grid of control points, smoothed by cubic interpolation.

    grid     – number of control points (fewer = smoother, more global deformation)
    max_disp – standard deviation of the shift of the control points in pixels
    """
    rng = rng or np.random.default_rng()
    h, w = shape
    # +3 points around the image, so that the deformation reaches its border
    gy, gx = grid[0] + 3, grid[1] + 3
    ctrl = rng.normal(0, max_disp, size=(2, gy, gx))
    ctrl = np.clip(ctrl, -2.5 * max_disp, 2.5 * max_disp)
    # cubic interpolation of the grid to the full resolution, its middle part covers the whole image
    big = [cv2.resize(c.astype(np.float32), (w * gx // (gx - 3), h * gy // (gy - 3)), interpolation=cv2.INTER_CUBIC) for c in ctrl]
    oy, ox = h * 1 // (gy - 3), w * 1 // (gx - 3)
    fy = big[0][oy:oy + h, ox:ox + w]
    fx = big[1][oy:oy + h, ox:ox + w]
    return fy.astype(np.float32), fx.astype(np.float32)


def ffd(image, mask=None, grid=(6, 6), max_disp=20.0, rng=None):
    h, w = image.shape[:2]
    fy, fx = ffd_field((h, w), grid, max_disp, rng)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_y, map_x = yy + fy, xx + fx
    img = cv2.remap(image, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    if mask is None:
        return img
    m = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, m


def load(name):
    img = cv2.imread(str(ROOT / "training_images" / name), cv2.IMREAD_GRAYSCALE)
    msk = cv2.imread(str(ROOT / "training_masks" / name), cv2.IMREAD_GRAYSCALE)
    return img, msk


def overlay(img, msk):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    rgb[msk == 255] = (0.5 * rgb[msk == 255] + 0.5 * np.array([0, 100, 255])).astype(np.uint8)  # vein blue
    rgb[msk == 128] = (0.5 * rgb[msk == 128] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)  # artery red
    return rgb


def preview(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(p.name for p in (ROOT / "training_images").glob("*.png"))
    name = args.name or names[0]
    img, msk = load(name)
    rng = np.random.default_rng(args.seed)
    settings = [("original", None), ("weak (8 px)", 8), ("medium (20 px)", 20), ("strong (35 px)", 35)]
    fig, ax = plt.subplots(2, len(settings), figsize=(4 * len(settings), 8))
    for i, (title, d) in enumerate(settings):
        if d is None:
            im, mk = img, msk
        else:
            im, mk = ffd(img, msk, grid=(args.grid, args.grid), max_disp=d, rng=rng)
        ax[0, i].imshow(im, cmap="gray"); ax[0, i].set_title(title)
        ax[1, i].imshow(overlay(im, mk))
        for a in ax[:, i]:
            a.axis("off")
    plt.tight_layout()
    out = Path(__file__).parent / "ffd_preview.png"
    plt.savefig(out, dpi=80)
    print("saved", out, "| image:", name)


def generate(args):
    out_i = Path(args.out) / "images"; out_m = Path(args.out) / "masks"
    out_i.mkdir(parents=True, exist_ok=True); out_m.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    names = sorted(p.name for p in (ROOT / "training_images").glob("*.png"))
    for name in names:
        img, msk = load(name)
        for k in range(args.n):
            d = rng.uniform(*args.disp)  # different strength of every variant
            im, mk = ffd(img, msk, grid=(args.grid, args.grid), max_disp=d, rng=rng)
            stem = Path(name).stem
            cv2.imwrite(str(out_i / f"{stem}_ffd{k}.png"), im)
            cv2.imwrite(str(out_m / f"{stem}_ffd{k}.png"), mk)
    print(f"{len(names) * args.n} pairs saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("preview"); a.add_argument("--name"); a.add_argument("--grid", type=int, default=6); a.add_argument("--seed", type=int, default=0)
    a.set_defaults(f=preview)
    b = sub.add_parser("generate"); b.add_argument("-n", type=int, default=5); b.add_argument("--grid", type=int, default=6)
    b.add_argument("--disp", type=float, nargs=2, default=(8.0, 12.0), metavar=("MIN", "MAX")); b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="RAVIR Dataset/train_ffd")
    b.set_defaults(f=generate)
    args = p.parse_args(); args.f(args)
