# How much the pre-encoder changes the RAVIR pictures and where: |x' - x| in vessels and elsewhere, the median removed.
# Then the network without the block (x' = x): does it need it?
import json
from pathlib import Path

import numpy as np
import torch

import ravir_deep as r

HERE = Path(__file__).parent
val = r.base.SampleDataset(r.base.DATA, 768, r.base.val_transform(r.base.TrainingConfig(encoder="sloctolyzer", image_size=768)))
data = r.WithMaps(val, [0, 1, 5, 8], False)
out = {}
for variant in ("morph4", "conv4"):
    for seed in (42, 1, 2):
        net = r.Network(variant)
        new = torch.nn.ModuleList([net.pre])
        new.load_state_dict(torch.load(HERE / f"results/ravir/{variant}_{seed}.pt"))
        net.cuda().eval()
        rows = []
        for i in range(4):
            x, mask = data[i]
            with torch.no_grad():
                change = (net.features(x[None].cuda())[0][0, 0].cpu() - x[0])
            if seed == 42 and i == 0:
                np.savez(HERE / f"results/ravir_{variant}_change.npz", x=x[0].numpy(), change=change.numpy(), mask=mask.numpy())
            e = (change - change.median()).abs()
            rows.append([e[mask > 0].mean().item(), e[mask == 0].mean().item(), x[0].std().item()])
        rows = np.mean(rows, 0)
        out[f"{variant}_{seed}"] = rows.tolist()
        print(variant, seed, "change in vessels %.4f, elsewhere %.4f, contrast of the picture %.3f" % tuple(rows))
(HERE / "results/ravir_effect.json").write_text(json.dumps(out))
