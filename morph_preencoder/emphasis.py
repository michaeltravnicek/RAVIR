# A fairer measure of the emphasis than in interpret.py: a block may add the same brightness everywhere, which hides what
# it emphasises. The median of the change in every picture and channel is subtracted before |x' - x| is taken.
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from blocks import TopHats
from toy import make
from train import BATCH, Network

HERE = Path(__file__).parent


def emphasis(change: torch.Tensor) -> torch.Tensor:
    return (change - change.flatten(2).median(2).values[..., None, None]).abs().amax(1)


if __name__ == "__main__":
    x, y, parts = make(256, 10_000, with_parts=True)
    objects, results = (y > 0).flatten().numpy(), []
    for file in sorted((HERE / "results/final").glob("*.json")):
        info = json.loads(file.read_text())
        if info["arm"] == "none" or not info["frozen"]:
            continue
        net = Network(info["arm"], True).cuda().eval()
        net.load_state_dict(torch.load(file.with_suffix(".pt"), map_location="cuda"))
        with torch.no_grad():
            e = torch.cat([emphasis(net.block(a.cuda()) - a.cuda()).cpu() for a in x.split(BATCH)])
        results.append({"arm": info["arm"], "pictures": info["pictures"], "seed": info["seed"],
                        "ap": average_precision_score(objects, e.flatten().numpy()), "emphasis": [e[parts == i].mean().item() for i in range(4)]})
    top = TopHats(False)(x)
    simple = {"větší z top-hatů 5": average_precision_score(objects, torch.maximum(top[:, 1], top[:, 4]).flatten().numpy()),
              "náhoda (podíl pixelů objektů)": float(objects.mean())}
    (HERE / "results/emphasis.json").write_text(json.dumps({"runs": results, "simple": simple}, ensure_ascii=False))
    for n in (16, 2048):
        for arm in ("fixed", "morph", "morph_conv", "conv"):
            r = [v for v in results if v["arm"] == arm and v["pictures"] == n]
            e = np.mean([v["emphasis"] for v in r], 0)
            print(n, arm, len(r), "ap", round(np.mean([v["ap"] for v in r]), 3), [round(v["ap"], 2) for v in r], "ratio", (e / e[0]).round(2))
    print(simple)
