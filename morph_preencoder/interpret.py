# Description:
# What the block in front of the network emphasises, on the 256 test pictures, all five seeds:
#   s            the learned weights of the operations
#   off          the change of Dice when one operation is switched off in the trained network
#   emphasis     |x' - x| (the largest of the three channels) in objects, thin lines, borders of large shapes, elsewhere
#   ap           average precision of the emphasis as a detector of object pixels, and the same for simple references
# It describes the block. What the network behind it does with it is measured only by `off` and `nothing`.

import json
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score

from blocks import NAMES
from toy import make
from train import BATCH, Network, evaluate

HERE = Path(__file__).parent
PARTS = ("jinde", "okraje velkých tvarů", "tenké čáry", "malé objekty")


@torch.no_grad()
def interpret(file: Path) -> dict:
    info = json.loads(file.read_text())
    net = Network(info["arm"], True).cuda().eval()
    net.load_state_dict(torch.load(file.with_suffix(".pt"), map_location="cuda"))
    block, full = net.block, evaluate(net, X, Y)
    change = torch.cat([(block(a) - a).abs().amax(1) for a in X.split(BATCH)]).cpu()
    maps = torch.cat([block.maps(a).std((0, 2, 3))[None] for a in X.split(BATCH)]).mean(0)
    names = (NAMES if block.tophats else []) + ([f"konvoluce {i + 1}" for i in range(block.s.shape[1] - len(NAMES) * bool(block.tophats))])
    off = {}
    for i, name in enumerate(names):
        block.off = [i]
        r = evaluate(net, X, Y)
        off[name] = [r["bright"] - full["bright"], r["dark"] - full["dark"]]
    groups = {"všechno": list(range(len(names)))}
    if info["arm"] == "morph_conv":
        groups |= {"všechny top-haty a gradient": list(range(7)), "celá konvoluce": list(range(7, len(names)))}
    for name, index in groups.items():
        block.off = index
        off[name] = [evaluate(net, X, Y)[c] - full[c] for c in ("bright", "dark")]
    return {"arm": info["arm"], "pictures": info["pictures"], "seed": info["seed"], "dice": full["dice"], "names": names,
            "s": block.s.cpu().tolist(), "size": (block.s.abs().amax(0) * maps).cpu().tolist(), "off": off,
            "emphasis": [change[P == i].mean().item() for i in range(4)],
            "ap": average_precision_score((Y.cpu() > 0).flatten().numpy(), change.flatten().numpy())}


if __name__ == "__main__":
    X, Y, P = make(256, 10_000, with_parts=True)
    X, Y = X.cuda(), Y.cuda()
    files = sorted(f for f in (HERE / "results/final").glob("*_1_*.json") if not f.name.startswith("none") and json.loads(f.read_text())["frozen"])
    results = [interpret(f) for f in files]
    (HERE / "results/interpretation.json").write_text(json.dumps(results, ensure_ascii=False))
    for r in results:
        print(r["arm"], r["pictures"], r["seed"], "dice", round(r["dice"], 3), "ap", round(r["ap"], 3), "emphasis", [round(v, 2) for v in r["emphasis"]])
