# The band hint against the exact mask and no hint, seed 42, own_test: numbers per picture and a picture of the answers and of the maps of the pre-encoder.
import sys
sys.argv = [sys.argv[0], "ravir_small_test"]
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import interpret_ravir as I
import ravir_small as m
from crop_ravir import thin_line

base, D = m.base, m.r.HERE / "results/ravir_small_test"
test = base.SampleDataset(base.DATA.parent / "own_test", 768, base.val_transform(base.TrainingConfig(image_size=768)))
I.MASKS = MASKS = [np.asarray(x) for x in test.masks]
I.THIN = [thin_line(x) for x in MASKS]
V = {"morph4": "bez nápovědy", "morph4+aux+hint": "přesná maska", "morph4+aux+hint+band": "pás kolem cév"}
held, answers, maps = m.r.WithMaps(test, range(4), False), {}, {}
for v in V:
    f = np.load(D / f"{v}_42.npz")
    p = [x.astype(np.float32) for x in f["prob"]]
    n, a = I.numbers(p), [base.vote_segments(x) for x in p]
    answers[v] = a
    r = json.loads((D / f"{v}_42.json").read_text())
    print(f"{v:22} voted {r['prob']['voted']} plain {r['prob']['plain']} swapped {r['prob']['swapped']} vessels {r['prob']['vessels']} thin {n['thin_found']:.4f} right {n['thin_right_class']:.4f} false {n['false_share']:.4f} nomap {r.get('nomap', {}).get('voted')} s {r['scales'][-1]}")
    print("   per picture Dice", [round(base.mean_dice(x, y), 3) for x, y in zip(a, MASKS)], "thin", [round(float(((x > 0) & t).sum() / t.sum()), 3) for x, t in zip(a, I.THIN)])
    if "aux" in v:
        net = m.SmallNetwork(v, 1)
        net.load_state_dict(torch.load(D / f"{v}_42.pt", map_location="cpu"))
        net.eval()
        with torch.no_grad():
            maps[v] = [net.pre.aux(m.r.Network.features(net, held[i][0][None])[1]).sigmoid()[0, 0].numpy() for i in range(4)]
        for name, target in (("the mask", MASKS), ("the band", [m.dilate(torch.tensor((x > 0).astype(np.float32))[None, None], m.TARGET)[0, 0].numpy() for x in MASKS])):
            q = [(z > 0.5) for z in maps[v]]
            print(f"   map against {name}: Dice {np.mean([2 * (x & (y > 0)).sum() / (x.sum() + (y > 0).sum()) for x, y in zip(q, target)]):.3f}, thin vessels under it {sum((x & t).sum() for x, t in zip(q, I.THIN)) / sum(t.sum() for t in I.THIN):.3f}, area {np.mean([x.mean() for x in q]):.3f}")
np.savez_compressed("/tmp/claude-1000/s/907821225147/scratchpad/maps.npz", **{k: np.stack(x) for k, x in maps.items()})
ARTERY, VEIN, SWAP, OTHER, BACK = ("#e34948", "#3987e5", "#ffd21f", "#6f6e69", "#111110")
rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))
i, s = 1, np.s_[230:614, 330:714]  # the same place of picture 2 in every panel
fig, axes = plt.subplots(2, 4, figsize=(17, 9.2), facecolor=BACK, layout="constrained")
def show(ax, x, t, **k):
    ax.imshow(x, interpolation="nearest", **k), ax.set_title(t, color="#f4f3ee", fontsize=13), ax.axis("off")
def paint(a, y):
    out = np.tile(rgb(BACK), (*y.shape, 1))
    out[(a > 0) != (y > 0)] = rgb(OTHER)
    for c, k in ((1, ARTERY), (2, VEIN)):
        out[(a == c) & (y == c)] = rgb(k)
    out[(a > 0) & (y > 0) & (a != y)] = rgb(SWAP)
    return out
show(axes[0, 0], np.asarray(test.images[i])[s], "výřez snímku 2")
show(axes[1, 0], paint(MASKS[i], MASKS[i])[s], "správná maska")
show(axes[0, 1], np.zeros((8, 8)), "bez nápovědy pre-encoder mapu nekreslí", cmap="gray", vmin=0, vmax=1)
for k, v in enumerate(V):
    if v in maps:
        show(axes[0, k + 1], maps[v][i][s], f"mapa pre-encoderu, {V[v]}", cmap="gray", vmin=0, vmax=1)
    show(axes[1, k + 1], paint(answers[v][i], MASKS[i])[s], f"odpověď sítě, {V[v]}")
fig.legend(handles=[matplotlib.patches.Patch(color=c, label=t) for c, t in ((ARTERY, "tepna správně"), (VEIN, "žíla správně"), (SWAP, "zaměněno"), (OTHER, "chybí nebo navíc"))], loc="outside lower center", ncols=4, frameon=False, labelcolor="#f4f3ee", fontsize=13)
fig.savefig(D / "4_pas.png", dpi=80, facecolor=BACK)
