"""Náhled augmentací z ../training.py (seznam AUGMENT) -> augment_preview.png

Použití: python algo/augment_preview.py [--name IR_Case_017] [--seed 0]
Nahoře každá augmentace zvlášť (vždy zapnutá), dole výsledky celého řetězce tak, jak je vidí síť.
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
from results import CLASS_COLORS
from training import AUGMENT

p = argparse.ArgumentParser()
p.add_argument("--name", default="IR_Case_017")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

data = SampleDataset(ROOT / "RAVIR Dataset" / "train_cv", 512, transform=None)
i = data.image_ids.index(args.name)
image, mask = data.images[i], data.masks[i]
with_grid = image.copy()  # u geometrických augmentací je na mřížce vidět, jak se obrázek zdeformoval
with_grid[::64], with_grid[:, ::64] = (255, 220, 0), (255, 220, 0)

panels = [("originál", image)]
for t in AUGMENT:
    t = copy.deepcopy(t)
    title, t.p = f"{type(t).__name__} (p={t.p})", 1.0
    source = with_grid if isinstance(t, A.DualTransform) else image
    panels.append((title, A.Compose([t], seed=args.seed)(image=source)["image"]))
panels += [("", None)] * (-len(panels) % 4)

chain = A.Compose(AUGMENT)
chain.set_random_state(np.random.default_rng(args.seed), random.Random(args.seed))  # stejně jako seed_worker
results = [chain(image=image, mask=mask) for _ in range(4)]
panels += [(f"celý řetězec {k}", r["image"]) for k, r in enumerate(results, 1)]
for k, r in enumerate(results, 1):  # maska musí sedět na cévy: tepna červená, žíla modrá
    overlay = np.where(r["mask"][..., None] > 0, 0.4 * r["image"] + 0.6 * CLASS_COLORS[r["mask"]], r["image"])
    panels.append((f"{k} s maskou", overlay.astype(np.uint8)))

fig, axes = plt.subplots(len(panels) // 4, 4, figsize=(16, 4.25 * len(panels) // 4))
for ax, (title, picture) in zip(axes.flat, panels):
    ax.axis("off")
    if picture is not None:
        ax.imshow(picture)
        ax.set_title(title, fontsize=13)
plt.tight_layout()
out = Path(__file__).parent / "augment_preview.png"
plt.savefig(out, dpi=75)
print("uloženo", out)
