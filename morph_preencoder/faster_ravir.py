# morph4 with ten times higher learning rate of the block (0.01, one seed): does the change stop being only contrast?
import json

import numpy as np
import torch

import ravir_deep as r
from contrast_split import split
from interpret_ravir import HERE, MASKS, THIN, data, different, numbers, predict, saved

net = r.Network("morph4")
net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(HERE / "results/ravir_faster/morph4_42_whole.pt").items()})
net.cuda().eval()
rows = []
for i in range(4):
    x = data[i][0][None].cuda()
    with torch.no_grad():
        c = (net.features(x)[0] - x)[0, 0].cpu().numpy()
    x = x[0, 0].cpu().numpy()
    w, line, rest = split(x, c)
    e, vessel = np.abs(rest), MASKS[i] > 0
    rows.append([w[1], 1 - rest.var() / c.var(), e[vessel].mean() / e[~vessel].mean(), e[THIN[i]].mean() / e[~vessel].mean(), rest.std() / x.std()])
out = dict(zip(("gain", "share of the variance", "rest in vessels / elsewhere", "rest in thin / elsewhere", "rest / contrast of x"), np.mean(rows, 0).tolist()))
p = predict(net)
out |= {"answers": numbers(p), "without the pre-encoder": numbers(predict(net, original=True)), "different from none0": different(p, saved("none0_42"))}
(HERE / "results/ravir_interpret/faster.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
