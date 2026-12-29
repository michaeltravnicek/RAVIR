# Convolutional and morphological pre-encoder in front of the small U-Net, side by side on the four held-out pictures.
# 1: answers of the seed with the middle difference, 2: how many of the seeds swap artery and vein at every place.
#   python small_pictures.py [ravir_small | ravir_small_test]        the second one: trained on all 18 pictures, own_test
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import maximum_filter

import interpret_ravir as I

D, base = Path(__file__).parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "ravir_small"), I.r.base
IMAGES = [I.val.images[i] for i in I.IDS]
if "test" in D.name:
    test = base.SampleDataset(base.DATA.parent / "own_test", 768, base.val_transform(base.TrainingConfig(image_size=768)))
    I.MASKS, IMAGES = [np.asarray(m) for m in test.masks], test.images
SEEDS, NAMES = [s for s in (42, 1, 2, 3, 4) if (D / f"morph4_{s}.npz").exists()], {"conv4": "konvoluční pre-encoder", "morph4": "morfologický pre-encoder"}
ARTERY, VEIN, SWAP, OTHER, BACK = "#e34948", "#3987e5", "#ffd21f", "#6f6e69", "#111110"
INK, MUTED = "#f4f3ee", "#c3c2b7"
rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))
A = {(v, s): [base.vote_segments(p.astype(np.float32)) for p in np.load(D / f"{v}_{s}.npz")["prob"]] for v in NAMES for s in SEEDS}
dice = {k: [base.training.mean_dice(a, m) if hasattr(base.training, "mean_dice") else base.mean_dice(a, m) for a, m in zip(x, I.MASKS)] for k, x in A.items()}
swap = {k: [base.swapped_share(a, m) for a, m in zip(x, I.MASKS)] for k, x in A.items()}

SHOWN = sorted(SEEDS, key=lambda s: np.mean(dice["morph4", s]) - np.mean(dice["conv4", s]))[len(SEEDS) // 2]
print("shown seed", SHOWN)


def paint(a, m):
    out = np.tile(rgb(BACK), (*m.shape, 1))
    out[(a > 0) != (m > 0)] = rgb(OTHER)
    out[(a == 1) & (m == 1)] = rgb(ARTERY)
    out[(a == 2) & (m == 2)] = rgb(VEIN)
    out[(a > 0) & (m > 0) & (a != m)] = rgb(SWAP)
    return out


def clean(ax, title="", size=11):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=size, pad=5)


number = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")
fig, axes = plt.subplots(4, 4, figsize=(16, 17.4), facecolor=BACK, layout="constrained")
fig.get_layout_engine().set(h_pad=0.12)
for k, (row, m) in enumerate(zip(axes, I.MASKS)):
    row[0].imshow(np.asarray(IMAGES[k]).squeeze(), cmap="gray")
    clean(row[0], f"snímek {k + 1}")
    row[1].imshow(paint(m, m), interpolation="nearest")
    clean(row[1], "správná maska")
    for ax, v in zip(row[2:], NAMES):
        ax.imshow(paint(A[v, SHOWN][k], m), interpolation="nearest")
        clean(ax, f"{NAMES[v]}\nDice {number(dice[v, SHOWN][k])}, zaměněno {number(100 * swap[v, SHOWN][k], 0)} %")
fig.legend(handles=[Patch(color=c, label=t) for c, t in ((ARTERY, "tepna správně"), (VEIN, "žíla správně"), (SWAP, "zaměněná tepna a žíla"), (OTHER, "céva chybí nebo je navíc"))],
           loc="outside lower center", ncols=4, frameon=False, labelcolor=INK, fontsize=13)
fig.savefig(D / "1_odpovedi.png", dpi=85, facecolor=BACK)

fig, axes = plt.subplots(2, 4, figsize=(17, 9.6), facecolor=BACK, layout="constrained")
fig.get_layout_engine().set(h_pad=0.12)
steps = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#4a3b12", "#8f6d12", "#cc9a10", "#ffd21f", "#fff6c4"], N=len(SEEDS))
for i, v in enumerate(NAMES):
    for k, m in enumerate(I.MASKS):
        n = sum(((A[v, s][k] > 0) & (m > 0) & (A[v, s][k] != m)).astype(int) for s in SEEDS)
        out = np.tile(rgb(BACK), (*m.shape, 1))
        out[m > 0] = rgb("#3a3a38")
        big = maximum_filter(n, 3)
        out[big > 0] = steps(big[big > 0] - 1)[:, :3]
        axes[i, k].imshow(out, interpolation="nearest")
        clean(axes[i, k], f"snímek {k + 1}, {NAMES[v]}\nzaměněno průměrně {number(100 * np.mean([swap[v, s][k] for s in SEEDS]), 0)} %")
fig.legend(handles=[Patch(color=steps(j), label=f"{j + 1} z {len(SEEDS)}") for j in range(len(SEEDS))] + [Patch(color="#3a3a38", label="céva bez záměny")], title="Kolik startů tu zaměnilo tepnu a žílu",
           loc="outside lower center", ncols=6, frameon=False, labelcolor=INK, title_fontproperties={"size": 13}, fontsize=12).get_title().set_color(INK)
fig.savefig(D / "2_zameny.png", dpi=85, facecolor=BACK)
for name, q in (("dice", dice), ("swapped", swap)):
    for k in range(4):
        c, o = (np.array([q[v, s][k] for s in SEEDS]) for v in NAMES)
        print(name, "picture", k + 1, f"conv {c.mean():.3f} morph {o.mean():.3f} diff {(o - c).mean():+.3f} higher {(o > c).sum()}/{len(SEEDS)}")
