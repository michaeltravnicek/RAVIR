# Pictures of the deep morphological network from the saved arrays: results/unet/1_..4_.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import interpret_unet as u
from figures_common import errors, legend, paint, show
from interpret_ravir import IDS, MASKS, data

OUT, crop = u.OUT, u.crop
i = IDS.index(crop["picture"])
s = np.s_[crop["y"]:crop["y"] + 256, crop["x"]:crop["x"] + 256]
x, mask = data[i][0][0].numpy(), MASKS[i]
low, high = np.percentile(x[s], (1, 99))
m = np.load(OUT / "9_morph_unet.npz")
nets = {"SLOctolyzer\n(předtrénovaný)": np.load(u.HERE / "results/ravir_interpret/arrays.npz")["p_none0"][i], "dilatace a eroze\n(od nuly)": m["p"][i]}
if (OUT / "9_conv_unet_fold1_seed42.npz").exists():
    nets["konvoluce, stejná síť\n(od nuly)"] = np.load(OUT / "9_conv_unet_fold1_seed42.npz")["p"][i]

# 1 the answers
fig, axes = plt.subplots(2, len(nets) + 1, figsize=(3.8 * (len(nets) + 1), 8.3), layout="constrained")
show(axes[0, 0], x[s], "výřez 256 × 256", vmin=low, vmax=high), show(axes[1, 0], paint(mask[s]), "správně")
for k, (n, p) in enumerate(nets.items(), 1):
    a = p.argmax(0)[s]
    show(axes[0, k], paint(a), n), show(axes[1, k], errors(a, mask[s]), "chyby")
legend(fig), fig.savefig(OUT / "1_odpovedi.png", dpi=110), plt.close(fig)

# 2 inside: in every level the channel which separates vessels from the rest best (chosen with the mask, only for the picture)
NAMES = {"down.0": "úroveň 1, 512 px", "down.1": "úroveň 2, 256 px", "down.2": "úroveň 3, 128 px", "down.3": "úroveň 4, 64 px", "down.4": "dno, 32 px",
         "up.0": "nahoru, 512 px", "up.1": "nahoru, 256 px", "up.2": "nahoru, 128 px", "up.3": "nahoru, 64 px"}


def resized(a, size=768):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((size, size), Image.BILINEAR))


def best(maps, target):
    """Index, sign and distance of the means of the channel which separates `target` best (in standard deviations)."""
    small = np.asarray(Image.fromarray(target.astype(np.float32)).resize(maps.shape[1:], Image.BOX))
    w1, w0 = small / small.sum(), (1 - small) / (1 - small).sum()
    d = ((maps * w1).sum((1, 2)) - (maps * w0).sum((1, 2))) / (maps.std((1, 2)) + 1e-6)
    j = int(np.abs(d).argmax())
    return j, np.sign(d[j]), abs(float(d[j]))


fig, axes = plt.subplots(2, 5, figsize=(17, 7.6), layout="constrained")
order = ["down.0", "down.1", "down.2", "down.3", "down.4", "up.3", "up.2", "up.1", "up.0"]
separation = {}
for ax, n in zip(axes.flat, order):
    maps = m[f"maps_{n}"].astype(np.float32)
    j, sign, d = best(maps, mask > 0)
    separation[n] = (d, best(maps * 1.0, mask == 1)[2])
    a = resized(maps[j] * sign)[s]
    show(ax, a, NAMES[n], vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.5))
show(axes.flat[9], paint(mask[s]), "správně")
fig.savefig(OUT / "2_co_vidi_urovne.png", dpi=110), plt.close(fig)

# 3 the five operations of the first level, the channel with the largest weight in the following mix
OPS = ["kopie", "dilatace", "eroze", "uzavření − x\n(tenké tmavé)", "x − otevření\n(tenké světlé)"]
import torch  # noqa: E402
weights = torch.load(u.HERE.parent / "cv_runs/9_morph_unet/fold1.pt", map_location="cpu")
fig, axes = plt.subplots(2, 5, figsize=(17, 7.6), layout="constrained")
used = {}
for b in range(2):
    z, w = m[f"maps_mix{b}"].astype(np.float32), weights[f"down.0.{b}.mix.0.weight"][:, :, 0, 0].norm(dim=0).numpy()
    power, c = w * z.std((1, 2)), len(z) // 5
    used[f"block {b + 1}"] = [round(float(power[k * c:(k + 1) * c].sum() / power.sum()), 3) for k in range(5)]
    for k in range(5):
        j = k * c + int(power[k * c:(k + 1) * c].argmax())
        a = resized(z[j])[s]
        show(axes[b, k], a, OPS[k] if b == 0 else "", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99))
axes[0, 0].set_ylabel("první blok"), axes[1, 0].set_ylabel("druhý blok")
fig.savefig(OUT / "3_operace_prvni_urovne.png", dpi=110), plt.close(fig)

# 4 the elements of the first level: the ones which changed the most
fig, axes = plt.subplots(2, 8, figsize=(15, 4.4), layout="constrained")
rows, line = [], []
for n in [k[4:] for k in m.files if k.startswith("new_")]:
    old, new = m[f"old_{n}"].reshape(-1, 5, 5), m[f"new_{n}"].reshape(-1, 5, 5)
    for j in range(len(old)):
        q = new[j] - new[j].max()
        w = np.exp(q * 2)  # the soft shape of the element, then its longer and shorter axis
        yy, xx = np.mgrid[-2:3, -2:3]
        cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
        t = np.array([[(w * (yy - cy) ** 2).sum(), (w * (yy - cy) * (xx - cx)).sum()], [(w * (yy - cy) * (xx - cx)).sum(), (w * (xx - cx) ** 2).sum()]]) / w.sum()
        e = np.sqrt(np.linalg.eigvalsh(t).clip(1e-9))
        line.append((n, e[1] / e[0]))
        if n.startswith("down.0"):
            rows.append((float(np.abs(new[j] - old[j]).max()), n, old[j], new[j]))
rows.sort(key=lambda r: -r[0])
for j, (_, n, old, new) in enumerate(rows[:8]):
    lo, hi = max(new.min(), -4), new.max()
    show(axes[0, j], old, "dilatace" if ".first" in n else "eroze", cmap="viridis", vmin=lo, vmax=hi)
    show(axes[1, j], new, "", cmap="viridis", vmin=lo, vmax=hi)
axes[0, 0].set_ylabel("na začátku"), axes[1, 0].set_ylabel("po učení")
fig.savefig(OUT / "4_strukturni_elementy.png", dpi=110), plt.close(fig)

# 5 where the networks look
which = {k: v for k, v in (("none0", "SLOctolyzer"), ("morph_unet", "dilatace a eroze"), ("conv_unet", "konvoluce")) if (OUT / f"occlusion_{k}.npz").exists()}
fig, axes = plt.subplots(2, len(which) * 2, figsize=(3.7 * len(which) * 2, 7.6), layout="constrained")
for q, what in enumerate(("tenká tepna", "tenká žíla")):
    for k, (v, name) in enumerate(which.items()):
        o = np.load(OUT / f"occlusion_{v}.npz")
        _, py, px = o["points"][q]
        for r, (key, title) in enumerate((("vessel", "je to céva?"), ("right", "tepna, nebo žíla?"))):
            ax, drop = axes[r, q * len(which) + k], np.clip(-o[key][q], 0, None)
            drop = drop / drop.max()
            show(ax, x[s], f"{what}: {name}\n{title}", vmin=low, vmax=high)
            h = ax.imshow(drop, cmap="hot", vmin=0, vmax=1, alpha=0.75 * drop ** 0.6, extent=(-6, 270, 270, -6), interpolation="bilinear")
            ax.set_xlim(0, 256), ax.set_ylim(256, 0)
            ax.plot(px - crop["x"], py - crop["y"], "o", mfc="none", mec="#37e0ff", ms=11, mew=2)
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), "hot"), ax=axes, shrink=0.6, label="vliv zakrytého místa (1 = největší v tomto obrázku)")
fig.savefig(OUT / "5_kam_se_sit_diva.png", dpi=110), plt.close(fig)
ratio = np.array([r for _, r in line])
print("share of the operations in the first level (copy, dilation, erosion, closing - x, x - opening)", used)
print("separation of vessels, of arteries", {k: (round(a, 2), round(b, 2)) for k, (a, b) in separation.items()})
print("elements", len(ratio), "longer/shorter axis median %.2f, over 1.5: %.0f %%, over 2: %.1f %%" % (np.median(ratio), 100 * (ratio > 1.5).mean(), 100 * (ratio > 2).mean()))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in json.loads((OUT / "9_morph_unet.json").read_text())["answers"].items()})
