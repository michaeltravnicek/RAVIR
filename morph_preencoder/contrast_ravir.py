# How much of the change is only contrast? Least squares change = a + g * x, per picture; the rest is what depends on the shapes.
# The same on the toy, where the same block helped. Is the answer of RAVIR networks kept when the change is replaced by its contrast part?
import json

import numpy as np
import torch

from contrast_split import split
from interpret_ravir import HERE, IDS, MASKS, THIN, data, different, load, numbers, predict

f = np.load(HERE / "results/ravir_interpret/arrays.npz")
out = {}


for v in ("morph4", "conv4"):
    rows = []
    for i in range(4):
        x, c = f["x"][i], f[f"change_{v}"][i].astype(np.float32)
        w, line, rest = split(x, c)
        vessel = MASKS[i] > 0
        e = np.abs(rest)
        rows.append([w[1], 1 - rest.var() / c.var(), e[vessel].mean() / e[~vessel].mean(), e[THIN[i]].mean() / e[~vessel].mean(), rest.std() / x.std()])
    out[v] = dict(zip(("gain", "share of the variance", "rest in vessels / elsewhere", "rest in thin / elsewhere", "rest / contrast of x"), np.mean(rows, 0).tolist()))
    net = load(v)
    full, old = predict(net), net.features

    def contrast(x, old=old):
        new, h = old(x)
        c, z = (new - x).float().flatten(), x.float().flatten()
        g = ((z - z.mean()) * (c - c.mean())).mean() / z.var()
        return x + c.mean() + g * (x - z.mean()), h
    net.features = contrast
    only = predict(net)
    out[v]["answers with contrast only"], out[v]["changed by that"] = numbers(only), different(full, only)
import deep
from toy import make
toy = {}
for v in ("morph4", "conv4"):
    rows = []
    for file in sorted((HERE / "results/final4").glob(f"{v}_*.pt")):
        net = deep.DeepNetwork(v, 0)
        net.load_state_dict(torch.load(file, map_location="cpu"), strict=False)
        net.cuda().eval()
        made = make(32, 777)
        x, mask = made[0], made[1]
        x = torch.as_tensor(np.asarray(x)).float().cuda()
        x = x[:, None] if x.ndim == 3 else x[:, :1]
        with torch.no_grad():
            c = (net.pre(x)[0] - x).cpu().numpy()
        x, mask = x[:, 0].cpu().numpy(), np.asarray(mask)
        for i in range(32):
            for k in range(3):
                w, line, rest = split(x[i], c[i, k])
                e = np.abs(rest - np.median(rest))
                rows.append([w[1], 1 - rest.var() / c[i, k].var(), e[mask[i] > 0].mean() / e[mask[i] == 0].mean(), rest.std() / x[i].std()])
    toy[v] = {"networks": len(rows) // 96, **dict(zip(("gain", "share of the variance", "rest in objects / elsewhere", "rest / contrast of x"), np.median(rows, 0).tolist()))} if rows else "no weights"
out["toy"] = toy
(HERE / "results/ravir_interpret/contrast.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
