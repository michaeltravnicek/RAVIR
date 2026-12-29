# Pictures for the third part: pasted objects, area top-hats and answers of the final networks on one new test picture.
import json
from pathlib import Path

import numpy as np
import torch

from deep import HERE, DeepNetwork, paste
from toy import make
from trees import area_top_hats

x, y = make(8, 30_000)
i, out = 1, {}
out["input"], out["mask"] = x[i, 0].numpy(), y[i].numpy()
torch.manual_seed(0)
a, b = make(8, 1000)
c, d = paste(a.cuda(), b.cuda())
out |= {"before": a[0, 0].numpy(), "before_mask": b[0].numpy(), "after": c[0, 0].cpu().numpy(), "after_mask": d[0].cpu().numpy()}
maps = area_top_hats(x[i, 0].numpy())
out["bright24"], out["dark24"] = maps[1], maps[4]
for arm in ("none0", "none0+paste", "conv4+paste", "morph4+paste"):
    file = next((HERE / "results/final4").glob(f"{arm}_0_16_0_*.pt"))
    net = DeepNetwork(arm, 0).cuda().eval()
    net.load_state_dict(torch.load(file))
    with torch.no_grad():
        out[f"answer_{arm}"] = net(x[i:i + 1].cuda()).argmax(1)[0].cpu().numpy()
        if net.pre:
            out[f"new_{arm}"] = net.pre(x[i:i + 1].cuda())[0][0].cpu().numpy()
np.savez(HERE / "results/pictures_deep.npz", **out)
