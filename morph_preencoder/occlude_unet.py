# On what does the answer in one thin artery and one thin vein depend? As occlude_ravir.py, for three networks and the same points.
# The points: thin, in the middle of the crop, right in the SLOctolyzer and in the morphological network, the median certainty of the second.
#   python occlude_unet.py none0 | morph_unet | conv_unet
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import interpret_unet as u
from interpret_ravir import IDS, MASKS, THIN, data, load

i, y0, x0, PATCH, STEP = IDS.index(u.crop["picture"]), u.crop["y"], u.crop["x"], 24, 12
slo, mine = (np.load(f)[k][i].astype(np.float32) for f, k in ((u.HERE / "results/ravir_interpret/arrays.npz", "p_none0"), (u.OUT / "9_morph_unet.npz", "p")))
points = []
for c in (1, 2):
    ok = THIN[i] & (MASKS[i] == c) & (slo.argmax(0) == c) & (mine.argmax(0) == c)
    inside = np.zeros_like(ok)
    inside[y0 + 40:y0 + 216, x0 + 40:x0 + 216] = True
    ys, xs = np.nonzero(ok & inside)
    m = np.argsort(mine[c, ys, xs], kind="stable")[len(ys) // 2]
    points.append((c, int(ys[m]), int(xs[m])))
kind = sys.argv[1]
folders = {"morph_unet": "9_morph_unet", "conv_unet": "9_conv_unet_fold1_seed42"}
net = load("none0") if kind == "none0" else u.load(kind, u.HERE.parent / "cv_runs" / folders[kind])
picture = (data[i][0] if kind == "none0" else u.PICTURES[i])[0].numpy()
f = picture.shape[0] / 768
blurred = cv2.GaussianBlur(picture, (0, 0), 15 * f)


@torch.no_grad()
def answers(batch: list[np.ndarray]) -> torch.Tensor:
    z = net(torch.from_numpy(np.stack(batch))[:, None].cuda()).float()
    z = F.interpolate(z, size=(768, 768), mode="bilinear", align_corners=False).log_softmax(1)
    return torch.stack([z[:, :, y, x] for _, y, x in points], 1).cpu()  # [N, points, 3]


start, z, batch, places = answers([picture])[0], [], [], list(range(-PATCH // 2, 256, STEP))
for dy in places:
    for dx in places:
        q = picture.copy()
        s = np.s_[round(max(y0 + dy, 0) * f):round((y0 + dy + PATCH) * f), round(max(x0 + dx, 0) * f):round((x0 + dx + PATCH) * f)]
        q[s] = blurred[s]
        batch.append(q)
        if len(batch) == 2:
            z.append(answers(batch))
            batch = []
z, n = torch.cat(z + ([answers(batch)] if batch else [])), len(places)
vessel = np.stack([(z[:, k, 1:].exp().sum(1) - start[k, 1:].exp().sum()).reshape(n, n) for k in range(2)])
right = np.stack([((z[:, k, c] - z[:, k, 3 - c]) - (start[k, c] - start[k, 3 - c])).reshape(n, n) for k, (c, _, _) in enumerate(points)])
np.savez(u.OUT / f"occlusion_{kind}.npz", vessel=vessel, right=right, points=np.array(points))
centre = np.array(places) + PATCH // 2
for k, (c, y, x) in enumerate(points):
    d = np.hypot(centre[:, None] + y0 - y, centre[None] + x0 - x)
    drop = np.clip(-right[k], 0, None)
    print(kind, "artery vein".split()[c - 1], (y, x), "probabilities", start[k].exp().numpy().round(2), "vessel drop", (-vessel[k]).max().round(2), "class drop", drop.max().round(1),
          "mean distance of the class evidence %.0f px" % ((drop * d).sum() / drop.sum()))
