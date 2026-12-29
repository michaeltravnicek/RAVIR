# Pre-encoder with the auxiliary output against the same one without it and against no pre-encoder. Fold 1, seeds 42, 1, 2.
#   python ravir_aux_after.py     -> results/ravir_aux/numbers.json, 1_co_se_naucil.png, 2_odpovedi.png
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import ravir_aux as a
import ravir_deep as r
from contrast_split import split
from crop_ravir import val  # noqa: F401
from figures_common import errors, legend, paint, show
from interpret_ravir import HERE, IDS, MASKS, THIN, data, different, numbers, predict

OUT, SEEDS, crop = HERE / "results/ravir_aux", (42, 1, 2), json.loads((HERE / "results/ravir_crop.json").read_text())
ARMS = {"none0": "ravir", "morph4": "ravir", "conv4": "ravir", "morph4+aux": "ravir_aux", "conv4+aux": "ravir_aux"}
out, answers, maps, changes = {"networks": {}, "map": {}, "without": {}}, {}, {}, {}
VESSEL = [m > 0 for m in MASKS]

for arm, folder in ARMS.items():
    for seed in SEEDS:
        f = np.load(HERE / f"results/{folder}/{arm}_{seed}.npz")
        p = answers[arm, seed] = [f["prob"][list(f["index"]).index(i)].astype(np.float32) for i in IDS]
        j = json.loads((HERE / f"results/{folder}/{arm}_{seed}.json").read_text())
        z = r.base.summary(p, MASKS)
        out["networks"][f"{arm} {seed}"] = {**{k: float(v) for k, v in z.items()}, **numbers(p), "with_ours": j["with_ours"]["voted"]}
    rows = [out["networks"][f"{arm} {s}"] for s in SEEDS]
    print("MEAN", arm, {k: round(float(np.mean([q[k] for q in rows])), 4) for k in rows[0]}, "voted", [round(q["voted"], 4) for q in rows], "thin", [round(q["thin_found"], 3) for q in rows])

for arm in list(ARMS)[1:]:
    for seed in SEEDS:
        r.base.training.SEED = seed
        r.base.set_seed()  # the same beginning as in main() of ravir_deep.py
        net = (a.AuxNetwork if arm.endswith("aux") else r.Network)(arm)
        begin = {n: q.detach().clone() for n, q in net.pre.named_parameters()}
        net.pre.load_state_dict({k[2:]: v for k, v in torch.load(HERE / f"results/{ARMS[arm]}/{arm}_{seed}.pt", map_location="cpu").items()})
        net.cuda().eval()
        rows = []
        for i in range(4):
            x = data[i][0][None].cuda()
            with torch.no_grad():
                new, h = net.features(x)
                m = net.pre.aux(h).sigmoid()[0, 0].cpu().numpy() if arm.endswith("aux") else None
            x, c = x[0, 0].cpu().numpy(), (new - x)[0, 0].cpu().numpy()
            w, _, rest = split(x, c)
            e = np.abs(rest)
            row = {"gain": w[1], "contrast share": 1 - rest.var() / c.var(), "rest / contrast of x": rest.std() / x.std(), "rest thin / elsewhere": e[THIN[i]].mean() / e[~VESSEL[i]].mean()}
            if m is not None:
                q = m > 0.5
                row |= {"AUC map": roc_auc_score(VESSEL[i].ravel(), m.ravel()), "AUC dark picture": roc_auc_score(VESSEL[i].ravel(), -x.ravel()),
                        "Dice of the map": 2 * (q & VESSEL[i]).sum() / (q.sum() + VESSEL[i].sum()), "thin in the map": (q & THIN[i]).sum() / THIN[i].sum()}
            rows.append(row)
            maps[arm, seed, i], changes[arm, seed, i] = m, c - np.median(c)
        mean = {k: float(np.mean([q[k] for q in rows])) for k in rows[0]}
        now = dict(net.pre.named_parameters())
        mean["elements moved"] = float(np.mean([float((now[n].cpu() - begin[n]).norm() / begin[n].norm()) for n in begin if "blocks" in n and n.endswith(("first.weight", "second.weight"))]))
        if arm.endswith("aux"):
            mean["s"] = float(net.pre.scale)
        out["map"][f"{arm} {seed}"] = mean
        print(arm, seed, {k: round(v, 3) for k, v in mean.items() if v is not None})

for arm in ("morph4+aux", "conv4+aux"):  # what happens when the finished network loses the map, or the whole pre-encoder
    net = a.AuxNetwork(arm)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(OUT / f"{arm}_42_whole.pt", map_location="cpu").items()})
    net.cuda().eval()
    full, s = predict(net), net.pre.scale.data.clone()
    net.pre.scale.data.zero_()
    q = predict(net)
    o = {"full": numbers(full), "without the map": {**numbers(q), "changed": different(full, q)}}
    net.pre.scale.data.copy_(s)
    q = predict(net, original=True)
    o["without the pre-encoder"] = {**numbers(q), "changed": different(full, q)}
    out["without"][arm] = o
    print(arm, {k: {n: round(v, 4) for n, v in z.items()} for k, z in o.items()})
(OUT / "numbers.json").write_text(json.dumps(out, indent=1))

i = IDS.index(crop["picture"])
s = np.s_[crop["y"]:crop["y"] + 256, crop["x"]:crop["x"] + 256]
x = data[i][0][0].numpy()[s]
low, high = np.percentile(x, (1, 99))
fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2), layout="constrained")
show(axes[0, 0], x, "výřez 256 × 256", vmin=low, vmax=high), show(axes[1, 0], paint(MASKS[i][s]), "správně")
top = np.percentile(np.abs(np.concatenate([changes[k, 42, i][s] for k in ("morph4", "morph4+aux", "conv4+aux")])), 99)
for ax, (arm, title) in zip((axes[0, 1], axes[0, 2], axes[0, 3]), (("morph4", "morfologie BEZ pomocného výstupu"), ("morph4+aux", "morfologie S pomocným výstupem"), ("conv4+aux", "konvoluce S pomocným výstupem"))):
    h = show(ax, changes[arm, 42, i][s], f"{title}\nco přidá do obrázku", cmap="RdBu_r", vmin=-top, vmax=top)
fig.colorbar(h, ax=axes[0], shrink=0.7, label="ztmaví (modrá) / zesvětlí (červená)")
axes[1, 1].axis("off")
for ax, arm, title in ((axes[1, 2], "morph4+aux", "morfologie"), (axes[1, 3], "conv4+aux", "konvoluce")):
    h = show(ax, maps[arm, 42, i][s], f"{title}: mapa „je to céva“", vmin=0, vmax=1)
fig.colorbar(h, ax=axes[1], shrink=0.7, label="pravděpodobnost cévy")
fig.savefig(OUT / "1_co_se_naucil.png", dpi=110), plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.3), layout="constrained")
show(axes[0, 0], x, "výřez 256 × 256", vmin=low, vmax=high), show(axes[1, 0], paint(MASKS[i][s]), "správně")
for k, (arm, title) in enumerate((("none0", "bez pre-encoderu"), ("morph4", "morfologie"), ("morph4+aux", "morfologie + pomocný výstup")), 1):
    q = answers[arm, 42][i].argmax(0)[s]
    show(axes[0, k], paint(q), title), show(axes[1, k], errors(q, MASKS[i][s]), "chyby")
legend(fig), fig.savefig(OUT / "2_odpovedi.png", dpi=110), plt.close(fig)
