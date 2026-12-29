# After the trainings with lines: all networks of fold 1 on the held-out pictures, next to those with round elements, and what the lines learned.
#   python lines_after.py       numbers -> results/lines/numbers.json, pictures 1_odpovedi.png, 2_usecky.png, 3_smery.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from skimage.feature import structure_tensor

import interpret_unet as u
import lines
import ravir_deep as r
from figures_common import errors, legend, paint, show
from interpret_ravir import IDS, MASKS, THIN, data, different, numbers
from unet_table import FOLDERS, R

OUT = u.HERE / "results/lines"
SEEDS = (42, 1, 2)
ALL = {"kulaté, morfologie": FOLDERS["morph_unet"], "kulaté, konvoluce": FOLDERS["conv_unet"],
       "úsečky, morfologie": [f"9_morph_unet_lines_fold1_seed{s}" for s in SEEDS], "úsečky, konvoluce": [f"9_conv_unet_lines_fold1_seed{s}" for s in SEEDS]}


def load(name: str, folder: str):
    net = (lines.LineUNet if name.startswith("úsečky") else lines.RoundUNet)(name.endswith("morfologie"))
    net.load_state_dict(torch.load(R / folder / "fold1.pt", map_location="cpu"))
    return net.cuda().eval()


p, rows = {}, {}
for name, folders in ALL.items():
    for s, f in zip(SEEDS, folders):
        if (R / f / "cv_results.json").exists():
            q = p[name, s] = u.predict(load(name, f))
            z = r.base.summary(q, MASKS)
            fold = json.loads((R / f / "cv_results.json").read_text())["folds"][0]
            rows[f"{name} {s}"] = {"voted": z["voted"], "swapped": z["swapped"], **numbers(q), "vessel": fold["dice_vessel_mean"], "best_epoch": fold["best_epoch"], "minutes": fold["minutes"]}
            print(name, s, {k: round(float(v), 3) for k, v in rows[f"{name} {s}"].items()})
for name in ALL:
    mine = [v for k, v in rows.items() if k.startswith(name)]
    print("MEAN", name, len(mine), {k: round(float(np.mean([v[k] for v in mine])), 3) for k in mine[0]} if mine else "")
means = {}
for name in ALL:
    q = [p[name, s] for s in SEEDS if (name, s) in p]
    if len(q) == 3:
        q = [np.mean([a[i] for a in q], 0) for i in range(4)]
        means[name] = {**r.base.summary(q, MASKS), **numbers(q)}
        print("three seeds together", name, {k: round(float(v), 3) for k, v in means[name].items()})
(OUT / "numbers.json").write_text(json.dumps({"networks": rows, "three together": means}, indent=1, ensure_ascii=False, default=float))

# 1 the answers in the crop with many thin vessels, seed 42
i, y, x = IDS.index(u.crop["picture"]), u.crop["y"], u.crop["x"]
s = np.s_[y:y + 256, x:x + 256]
picture = data[i][0][0].numpy()[s]
fig, axes = plt.subplots(2, 5, figsize=(19, 8.3), layout="constrained")
show(axes[0, 0], picture, "výřez 256 × 256", vmin=np.percentile(picture, 1), vmax=np.percentile(picture, 99)), show(axes[1, 0], paint(MASKS[i][s]), "správně")
for k, name in enumerate(ALL, 1):
    a = p[name, 42][i].argmax(0)[s]
    show(axes[0, k], paint(a), name), show(axes[1, k], errors(a, MASKS[i][s]), "chyby")
legend(fig), fig.savefig(OUT / "1_odpovedi.png", dpi=110), plt.close(fig)

# 2 the learned lines of the first level, seed 42: every row one line, before and after the training
net = load("úsečky, morfologie", ALL["úsečky, morfologie"][0])
r.base.training.SEED = 42
r.base.set_seed()  # the same beginning as in cross_validation() of cv.py
old = dict(lines.LineUNet(True).named_parameters())
new = {n: q.detach().cpu() for n, q in net.named_parameters()}
names = [n for n in new if n.endswith((".first.weight", ".second.weight")) and new[n].shape[1] == lines.LENGTH]
a, b = (torch.cat([z[n].detach() for n in names]).numpy() for z in (old, new))
a, b = a - a.max(1, keepdims=True), b - b.max(1, keepdims=True)
reach = [(np.exp(2 * z) @ np.ones(lines.LENGTH)) for z in (a, b)]  # soft number of the points which matter
print("lines", len(a), "points which matter (soft count of 15), median before %.1f, after %.1f" % tuple(np.median(z) for z in reach), "correlation before : after %.2f" % np.corrcoef(a.ravel(), b.ravel())[0, 1])
fig, axes = plt.subplots(1, 2, figsize=(11, 7), layout="constrained")
order = np.argsort(reach[1])
for ax, z, t in zip(axes, (a, b), ("na začátku", "po učení")):
    h = ax.imshow(z[order], cmap="viridis", vmin=-3, vmax=0, aspect="auto", interpolation="nearest")
    ax.set_title(f"{t}: {len(a)} úseček, řádek = jedna"), ax.set_xlabel("bod úsečky"), ax.set_xticks([0, 7, 14], ["−7", "střed", "+7"]), ax.set_yticks([])
fig.colorbar(h, ax=axes, shrink=0.7, label="váha bodu (0 = rozhoduje, −3 = skoro nikdy)")
fig.savefig(OUT / "2_usecky.png", dpi=110), plt.close(fig)

# 3 the response of the lines on thin vessels by the angle between the line and the vessel, all seeds, first block on the way down
edges, curves = np.linspace(0, 90, 7), {}
for name, title in (("úsečky, morfologie", "morfologie: top-haty"), ("úsečky, konvoluce", "konvoluce: ReLU")):
    for seed, f in zip(SEEDS, ALL[name]):
        if (name, seed) not in p:
            continue
        net, seen = load(name, f), []
        hook = net.down[0][0].mix.register_forward_pre_hook(lambda m, z: seen.append(z[0][0].cpu().numpy()))
        total = []
        for k in range(4):
            with torch.no_grad():
                net(u.PICTURES[k][None].cuda())
            maps = seen.pop()
            c = len(maps) // 5
            both = np.abs(maps[3 * c:] if name.endswith("morfologie") else maps[c:3 * c])  # top-hats, or the first ReLU of each line
            yy, xy, xx = structure_tensor((MASKS[k] > 0).astype(float), sigma=3, order="rc")
            along = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90  # direction of the vessel, x to the right, y down
            t = THIN[k]
            for j, m in enumerate(both):
                big = np.asarray(Image.fromarray(m.astype(np.float32)).resize((768, 768), Image.BILINEAR))
                diff = np.abs((along[t] - 180 / lines.DIRECTIONS * ((j % c) // (c // lines.DIRECTIONS)) + 90) % 180 - 90)
                bins = np.clip(np.digitize(diff, edges) - 1, 0, 5)
                background = big[MASKS[k] == 0].mean()
                if background > 1e-4:
                    total.append([big[t][bins == q].mean() / background if (bins == q).any() else np.nan for q in range(6)])
        hook.remove()
        curves.setdefault(title, []).append(np.nanmedian(total, 0))
fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
for (title, v), color in zip(curves.items(), ("#2a78d6", "#eb6834")):
    for one in v:
        ax.plot((edges[1:] + edges[:-1]) / 2, one, color=color, lw=1, alpha=0.4)
    ax.plot((edges[1:] + edges[:-1]) / 2, np.mean(v, 0), color=color, lw=2.5, marker="o", label=title)
    print("response by the angle", title, np.round(np.mean(v, 0), 2))
ax.axhline(1, color="#888", lw=1, ls="--"), ax.set_xlabel("úhel mezi úsečkou a tenkou cévou (°)"), ax.set_ylabel("odezva proti pozadí (1 = stejná)")
ax.spines[["top", "right"]].set_visible(False), ax.legend(frameon=False), ax.set_title("první úroveň: jak úsečky reagují na tenké cévy")
fig.savefig(OUT / "3_smery.png", dpi=110), plt.close(fig)
