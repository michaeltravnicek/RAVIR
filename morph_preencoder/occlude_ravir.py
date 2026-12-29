# On what does the answer in two thin vessels depend? A 24x24 patch of the picture is blurred, the patch moves over the crop.
import json
import sys

import cv2
import numpy as np
import torch

from interpret_ravir import HERE, IDS, MASKS, THIN, data, load

crop = json.loads((HERE / "results/ravir_crop.json").read_text())
i, y0, x0, PATCH, STEP = IDS.index(crop["picture"]), crop["y"], crop["x"], 24, 12
x = data[i][0][0].numpy()
blurred, ramp = cv2.GaussianBlur(x, (0, 0), 15), np.zeros((768, 768), np.float32)
variant = sys.argv[1]
net = load(variant)


@torch.no_grad()
def answer(picture: np.ndarray) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(torch.from_numpy(picture)[None, None].cuda()).float()[0].log_softmax(0).cpu()


start = answer(x)
# the points: thin artery and thin vein in the middle of the crop, right in both networks, the median certainty (none0 decides)
p = np.load(HERE / "results/ravir_interpret/arrays.npz")
a, b = p["p_none0"][i].argmax(0), p["p_morph4"][i].argmax(0)
points = []
for c in (1, 2):
    ok = THIN[i] & (MASKS[i] == c) & (a == c) & (b == c)
    inside = np.zeros_like(ok)
    inside[y0 + 50:y0 + 206, x0 + 50:x0 + 206] = True
    ys, xs = np.nonzero(ok & inside)
    order = np.argsort(p["p_none0"][i][c, ys, xs], kind="stable")
    points.append((c, int(ys[order[len(order) // 2]]), int(xs[order[len(order) // 2]])))
places = list(range(-PATCH // 2, 256, STEP))
vessel, right = np.zeros((2, len(places), len(places))), np.zeros((2, len(places), len(places)))
for m, dy in enumerate(places):
    for n, dx in enumerate(places):
        q = x.copy()
        s = np.s_[max(y0 + dy, 0):y0 + dy + PATCH, max(x0 + dx, 0):x0 + dx + PATCH]
        q[s] = blurred[s]
        new = answer(q)
        for k, (c, y, z) in enumerate(points):
            vessel[k, m, n] = new[1:, y, z].exp().sum() - start[1:, y, z].exp().sum()
            right[k, m, n] = (new[c, y, z] - new[3 - c, y, z]) - (start[c, y, z] - start[3 - c, y, z])
np.savez(HERE / f"results/ravir_interpret/occlusion_{variant}.npz", vessel=vessel, right=right, points=np.array(points), places=np.array(places))
print(variant, points, [start[:, y, z].exp().numpy().round(2).tolist() for _, y, z in points], "largest drop of vessel", vessel.min((1, 2)).round(2), "of the class", right.min((1, 2)).round(2))
