"""Co dělají jednotlivé augmentace z ../training.py (seznam AUGMENT) -> augment_geometry.png, augment_intensity.png

Použití: python algo/augment_explain.py [--name IR_Case_017]
Každá augmentace se 40x náhodně vylosuje se svým skutečným rozsahem a ukáže se slabý, střední a silný výsledek.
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
    "HorizontalFlip": "zrcadlí\nvlevo ↔ vpravo",
    "VerticalFlip": "zrcadlí\nnahoře ↔ dole",
    "Affine": "otočí, zvětší nebo zmenší\na zkosí celý obrázek,\nrovné čáry zůstanou rovné",
    "ElasticTransform": "plynule zvlní obrázek,\nkaždé místo se posune\ntrochu jinam",
    "FFD": "posune síť 6×6 bodů\na obrázek mezi nimi\nplynule natáhne",
    "RandomBrightnessContrast": "zesvětlí nebo ztmaví\na změní kontrast",
    "Illumination": "nerovnoměrné osvětlení,\njedna část je světlejší\nnež druhá",
    "GaussNoise": "přidá náhodné zrnění,\njako šum kamery",
}
SIGNED = ("RandomBrightnessContrast",)  # tady nejde o slabé/silné, ale o tmavší/světlejší
ZOOM = ("GaussNoise",)  # v celém obrázku by nebyl vidět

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
    """Tři z 40 náhodných výsledků (slabý, střední, silný) jako dvojice obrázek, maska."""
    t = copy.deepcopy(transform)
    t.p = 1.0
    chain = A.Compose([t], additional_targets={"coords": "image"})
    chain.set_random_state(np.random.default_rng(0), random.Random(0))
    geometric = isinstance(t, A.DualTransform)
    # y a x souřadnice jako "obrázek": je z nich přesně vidět, o kolik se co posunulo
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
    print(f"{type(t).__name__:25s}", "slabá / střední / silná:", *(f"{results[k][0]:.1f}" for k in (0, 20, -1)),
          "px posun" if geometric else "změna jasu")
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
        row[0].set_title("originál" + (" (výřez)" if name in ZOOM else ""))
        row[0].set_ylabel(f"{name}\n\n{TEXT.get(name, '')}\n\nna {t.p:.0%} obrázků", rotation=0, ha="right",
                          va="center", fontsize=12, labelpad=12)
        chosen = samples(t)
        if "Flip" in name:
            row[1].imshow(chosen[0][1]), row[1].set_title("výsledek (vždy stejný)")
        else:
            titles = ("nejtmavší", "střední", "nejsvětlejší") if name in SIGNED else ("slabá", "střední", "silná")
            for ax, title, (_, img, _) in zip(row[1:4], titles, chosen):
                ax.imshow(img[crop]), ax.set_title(title)
        _, img, msk = chosen[-1]
        if geometric:  # cévy před (šedě) a po (oranžově)
            before_after = np.full((512, 512, 3), 255, np.uint8)
            before_after[mask > 0] = (185, 185, 185)
            before_after[msk > 0] = (225, 95, 0)
            row[4].imshow(before_after), row[4].set_title("cévy: šedě před, oranžově po")
        else:
            diff = (img.astype(float) - image).mean(-1)[crop]
            limit = max(np.percentile(np.abs(diff), 99), 1)
            shown = row[4].imshow(diff, cmap="RdBu_r", vmin=-limit, vmax=limit)
            row[4].set_title("změna jasu u poslední varianty")
            fig.colorbar(shown, ax=row[4], shrink=0.8)
    out = Path(__file__).parent / out_name
    fig.savefig(out, dpi=80)
    print("uloženo", out)


figure([t for t in AUGMENT if isinstance(t, A.DualTransform)], "augment_geometry.png")
figure([t for t in AUGMENT if not isinstance(t, A.DualTransform)], "augment_intensity.png")
