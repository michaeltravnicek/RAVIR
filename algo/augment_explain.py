"""What every augmentation of ../training.py (list AUGMENT) does -> augment_geometry.png, augment_intensity.png

Usage: python algo/augment_explain.py [--name IR_Case_017]
Every augmentation is drawn 40 times with its real range and a weak, a medium and a strong result are shown.
"""
import argparse
import copy
import random
import sys
from pathlib import Path

import albumentations as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from dataset import SampleDataset
from training import AUGMENT

TEXT = {
    "HorizontalFlip": "mirrors\nleft ↔ right",
    "VerticalFlip": "mirrors\ntop ↔ bottom",
    "Affine": "rotates, scales and shears\nthe whole image,\nstraight lines stay straight",
    "ElasticTransform": "smoothly waves the image,\nevery place moves\na bit differently",
    "FFD": "moves a grid of 6×6 points\nand smoothly stretches\nthe image between them",
    "RandomBrightnessContrast": "brightens or darkens\nand changes the contrast",
    "Illumination": "uneven illumination,\none part is brighter\nthan the other",
    "GaussNoise": "adds random grain,\nlike camera noise",
}
SIGNED = ("RandomBrightnessContrast",)  # not weak/strong but darker/brighter
ZOOM = ("GaussNoise",)  # would not be visible in the whole image

p = argparse.ArgumentParser()
p.add_argument("--name", default="IR_Case_017")
args = p.parse_args()

data = SampleDataset(ROOT / "RAVIR Dataset" / "train_cv", 512, transform=None)
i = data.image_ids.index(args.name)
image, mask = data.images[i], data.masks[i]
grid = image.copy()
for k in range(0, 512, 64):
    grid[k:k + 2], grid[:, k:k + 2] = (255, 220, 0), (255, 220, 0)


def samples(transform):
    """Three of 40 random results (weak, medium, strong) as (strength, image, mask)."""
    t = copy.deepcopy(transform)
    t.p = 1.0
    chain = A.Compose([t], additional_targets={"coords": "image"})
    chain.set_random_state(np.random.default_rng(0), random.Random(0))
    geometric = isinstance(t, A.DualTransform)
    # y and x coordinates as an "image": they show exactly how far every pixel moved
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    results = []
    for _ in range(40):
        if geometric:
            out = chain(image=grid, mask=mask, coords=np.dstack([yy, xx, xx]) / 512)
            c = out["coords"] * 512
            strength = np.hypot(c[..., 0] - yy, c[..., 1] - xx).mean()
        else:
            out = chain(image=image, mask=mask)
            diff = out["image"].astype(float) - image
            strength = diff.mean() if type(t).__name__ in SIGNED else np.abs(diff).mean()
        results.append((strength, out["image"], out["mask"]))
    results.sort(key=lambda r: r[0])
    print(f"{type(t).__name__:25s}", "weak / medium / strong:", *(f"{results[k][0]:.1f}" for k in (0, 20, -1)),
          "px shift" if geometric else "change of brightness")
    return [results[0], results[20], results[-1]]


def figure(transforms, out_name):
    fig, axes = plt.subplots(len(transforms), 5, figsize=(17, 3.45 * len(transforms)), layout="constrained")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
    for row, t in zip(axes, transforms):
        name = type(t).__name__
        geometric = isinstance(t, A.DualTransform)
        crop = (slice(330, 490), slice(180, 340)) if name in ZOOM else (slice(None), slice(None))
        row[0].imshow((grid if geometric else image)[crop], vmin=0, vmax=255)
        row[0].set_title("original" + (" (crop)" if name in ZOOM else ""))
        row[0].set_ylabel(f"{name}\n\n{TEXT.get(name, '')}\n\nin {t.p:.0%} of images", rotation=0, ha="right",
                          va="center", fontsize=12, labelpad=12)
        chosen = samples(t)
        if "Flip" in name:
            row[1].imshow(chosen[0][1]), row[1].set_title("result (always the same)")
        else:
            titles = ("darkest", "medium", "brightest") if name in SIGNED else ("weak", "medium", "strong")
            for ax, title, (_, img, _) in zip(row[1:4], titles, chosen):
                ax.imshow(img[crop]), ax.set_title(title)
        _, img, msk = chosen[-1]
        if geometric:  # vessels before (gray) and after (orange)
            before_after = np.full((512, 512, 3), 255, np.uint8)
            before_after[mask > 0] = (185, 185, 185)
            before_after[msk > 0] = (225, 95, 0)
            row[4].imshow(before_after), row[4].set_title("vessels: gray before, orange after")
        else:
            diff = (img.astype(float) - image).mean(-1)[crop]
            limit = max(np.percentile(np.abs(diff), 99), 1)
            shown = row[4].imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
            row[4].set_title("change of brightness, last variant")
            fig.colorbar(shown, ax=row[4], shrink=0.8)
    out = Path(__file__).parent / out_name
    fig.savefig(out, dpi=80)
    print("saved", out)


figure([t for t in AUGMENT if isinstance(t, A.DualTransform)], "augment_geometry.png")
figure([t for t in AUGMENT if not isinstance(t, A.DualTransform)], "augment_intensity.png")
