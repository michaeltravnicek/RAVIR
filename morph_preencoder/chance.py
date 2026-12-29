# What score would the best operation get by chance? The gradient of one picture is compared with the maps of another picture.
import json

import numpy as np
import torch

from twice import CANDIDATES, HERE, chosen, choose, fit, input_gradient, make, new_network

out = {}
for pictures, seeds in ((16, (0, 1, 2)), (2048, (0, 1, 2))):
    for seed in seeds:
        lr = chosen()["none", 1, pictures][0]
        x, y = (part.cuda() for part in make(pictures, 1000 + seed))
        parts = []
        for left_out in torch.arange(pictures).chunk(4)[:4 if pictures == 16 else 1]:
            kept = torch.ones(pictures, dtype=torch.bool)
            kept[left_out] = False
            helper = new_network(seed)
            fit(helper, x[kept.cuda()], y[kept.cuda()], seed, lr, 0)
            parts.append((input_gradient(helper, x[left_out.cuda()], y[left_out.cuda()]), x[left_out.cuda()]))
        gradient, seen = (torch.cat(v) for v in zip(*parts))
        everything = list(range(len(CANDIDATES)))
        real = max(choose(gradient, seen, everything, 1)[1][0])
        shift = [max(choose(gradient.roll(k, 0), seen, everything, 1)[1][0]) for k in (1, 2, 3, 5, 7)]
        out[f"{pictures}_{seed}"] = {"real": real, "chance": shift}
        print(pictures, seed, round(real, 5), np.round(shift, 5), flush=True)
(HERE / "results/chance.json").write_text(json.dumps(out))
