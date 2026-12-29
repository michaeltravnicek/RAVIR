# Pictures for the interpretation, from the saved arrays: results/ravir_interpret/1_..5_.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb

import deep
from contrast_split import split
from interpret_ravir import HERE, IDS
from toy import make

OUT = HERE / "results/ravir_interpret"
f, crop = np.load(OUT / "arrays.npz"), json.loads((HERE / "results/ravir_crop.json").read_text())
i, s = IDS.index(crop["picture"]), np.s_[crop["y"]:crop["y"] + 256, crop["x"]:crop["x"] + 256]
x, mask, thin = f["x"][i], f["masks"][i], f["thin"][i]
low, high = np.percentile(x[s], (1, 99))
ARTERY, VEIN, MISSED, FALSE, SWAPPED = map(to_rgb, ("#f07848", "#4a90e2", "#f5d547", "#8a8a8a", "#e23fc4"))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.facecolor": "white"})


def paint(answer):
    out = np.zeros((*answer.shape, 3))
    out[answer == 1], out[answer == 2] = ARTERY, VEIN
    return out


def errors(answer, m):
    out = paint(m) * 0.35
    out[(m > 0) & (answer == 0)], out[(m == 0) & (answer > 0)] = MISSED, FALSE
    out[(m > 0) & (answer > 0) & (answer != m)] = SWAPPED
    return out


def show(ax, picture, title, **how):
    how = {"cmap": "gray", "interpolation": "nearest", **how}
    h = ax.imshow(picture, **how)
    ax.set_title(title), ax.set_xticks([]), ax.set_yticks([])
    return h


# 1 the answers
names = {"none0": "bez bloku", "morph4": "s morfologií", "conv4": "s konvolucí"}
answers = {v: f[f"p_{v}"][i].argmax(0) for v in names}
fig, axes = plt.subplots(2, 4, figsize=(15, 8.1), layout="constrained")
show(axes[0, 0], x[s], "výřez 256 × 256", vmin=low, vmax=high)
show(axes[1, 0], paint(mask[s]), "správně: tepny a žíly")
stats = {}
for k, v in enumerate(names, 1):
    a, m, t = answers[v][s], mask[s], thin[s]
    stats[v] = dict(thin_found=float((a > 0)[t].mean()), thin_right=float((a == m)[t & (a > 0)].mean()), dice=[float(2 * ((a == c) & (m == c)).sum() / ((a == c).sum() + (m == c).sum())) for c in (1, 2)])
    show(axes[0, k], paint(a), f"odpověď {names[v]}")
    show(axes[1, k], errors(a, m), f"chyby {names[v]}")
stats["different"] = float((answers["none0"] != answers["morph4"])[s][(answers["none0"][s] > 0) | (answers["morph4"][s] > 0)].mean())
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ARTERY, VEIN, MISSED, FALSE, SWAPPED)]
fig.legend(handles, ["tepna", "žíla", "přehlédnutá céva", "céva navíc", "prohozená tepna a žíla"], loc="outside lower center", ncols=5, frameon=False)
fig.savefig(OUT / "1_odpovedi.png", dpi=110), plt.close(fig)

# 2 what the encoder does: the change, its contrast part, the rest, the five operations
change = f["change_morph4"][i].astype(np.float32)
w, line, rest = split(x, change)
fig, axes = plt.subplots(2, 5, figsize=(17, 7.6), layout="constrained")
show(axes[0, 0], x[s], "x, vstup", vmin=low, vmax=high)
show(axes[0, 1], (x + change)[s], "x′, co dostane síť", vmin=low, vmax=high)
top = np.percentile(np.abs(change[s]), 99)
for ax, c, t in zip(axes[0, 2:], (change, line - np.median(line), rest), ("změna x′ − x", "z toho jen kontrast", "z toho zbytek (tvary)")):
    h = show(ax, c[s], t, cmap="RdBu_r", vmin=-top, vmax=top)
fig.colorbar(h, ax=axes[0, 2:], shrink=0.8, label="změna jasu (jas je 0 až 1)")
part = f["parts_morph4"][i].astype(np.float32).sum(0)
for ax, c, t in zip(axes[1], part, ("kopie", "dilatace", "eroze", "uzavření − x\n(černý top-hat)", "x − otevření\n(bílý top-hat)")):
    h = show(ax, c[s], f"přispívá {t}", cmap="RdBu_r", vmin=-top, vmax=top)
fig.colorbar(h, ax=axes[1], shrink=0.8)
fig.savefig(OUT / "2_co_dela_blok.png", dpi=110), plt.close(fig)

# 3 the same block on the toy, where it helped. Every rest is divided by the contrast of its own picture.
net = deep.DeepNetwork("morph4", 0)
file = sorted((HERE / "results/final4").glob("morph4_0_16_0_*.pt"))[0]
missing = net.load_state_dict(torch.load(file, map_location="cpu"), strict=False)
assert not missing.missing_keys and not missing.unexpected_keys, missing
net.cuda().eval()
images, masks = make(8, 777)
with torch.no_grad():
    c = (net.pre(images.cuda().float())[0].cpu() - images).numpy()
k = int(np.argmax([(m > 0).sum() for m in masks]))
tx = images[k, 0].numpy()
trest = [split(tx, c[k, j])[2] for j in range(3)]
channel = int(np.argmax([r.std() for r in trest]))
fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), layout="constrained")
show(axes[0, 0], tx, "hračka: vstup"), show(axes[0, 1], paint(masks[k].numpy()), "co se hledá")
show(axes[0, 2], trest[channel] / tx.std(), "zbytek změny (tvary)", cmap="RdBu_r", vmin=-2, vmax=2)
show(axes[1, 0], x[s], "RAVIR: vstup", vmin=low, vmax=high), show(axes[1, 1], paint(mask[s]), "co se hledá")
h = show(axes[1, 2], rest[s] / x.std(), "zbytek změny (tvary)", cmap="RdBu_r", vmin=-2, vmax=2)
fig.colorbar(h, ax=axes[:, 2], shrink=0.7, label="násobek kontrastu obrázku, stejná stupnice")
fig.savefig(OUT / "3_hracka_a_ravir.png", dpi=110), plt.close(fig)

# 4 the elements before and after the training: the ones which changed the most
pairs = []
for b in range(4):
    for e in ("first", "second"):
        old, new = (f[f"{t}_morph4_blocks.{b}.{e}.weight"].reshape(-1, 5, 5) for t in ("old", "new"))
        pairs += [(float(np.abs(new[j] - old[j]).max()), b + 1, "dilatace" if e == "first" else "eroze", old[j], new[j]) for j in range(len(old))]
pairs.sort(key=lambda r: -r[0])
fig, axes = plt.subplots(2, 8, figsize=(15, 4.4), layout="constrained")
for j, (_, b, e, old, new) in enumerate(pairs[:8]):
    show(axes[0, j], old, f"blok {b}\n{e}", cmap="viridis", vmin=-2, vmax=0.3)
    h = show(axes[1, j], new, "", cmap="viridis", vmin=-2, vmax=0.3)
axes[0, 0].set_ylabel("na začátku"), axes[1, 0].set_ylabel("po učení")
fig.colorbar(h, ax=axes, shrink=0.8, label="hodnota elementu")
fig.savefig(OUT / "4_strukturni_elementy.png", dpi=110), plt.close(fig)
moves = [r[0] for r in pairs]

# 5 where the network looks
fig, axes = plt.subplots(2, 4, figsize=(15, 7.8), layout="constrained")
for r, (name, key, unit, limit) in enumerate((("je to céva?", "vessel", "pokles pravděpodobnosti cévy", 1), ("tepna, nebo žíla?", "right", "pokles jistoty správné třídy (logit)", 6))):
    n = 0
    for q, what in enumerate(("tenká tepna", "tenká žíla")):
        for v in ("none0", "morph4"):
            o = np.load(OUT / f"occlusion_{v}.npz")
            c, py, px = o["points"][q]
            ax = axes[r, n]
            show(ax, x[s], f"{what}, {names[v]}\n{name}", vmin=low, vmax=high)
            drop = np.clip(-o[key][q], 0, limit)
            h = ax.imshow(drop, cmap="hot", vmin=0, vmax=limit, alpha=0.75 * (drop / limit) ** 0.6, extent=(-6, 270, 270, -6), interpolation="bilinear")
            ax.set_xlim(0, 256), ax.set_ylim(256, 0)
            ax.plot(px - crop["x"], py - crop["y"], "o", mfc="none", mec="#37e0ff", ms=11, mew=2)
            n += 1
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, limit), "hot"), ax=axes[r], shrink=0.8, label=unit)
fig.savefig(OUT / "5_kam_se_sit_diva.png", dpi=110), plt.close(fig)
print(json.dumps(stats, indent=1), "largest change of an element", max(moves), "median", float(np.median(moves)), "contrast of the crop picture", w[1])
