# Share of small objects which the saved networks found (at least one half of the pixels with the right class) and the
# number of false spots per picture. Test pictures, all final runs of the first comparison and of the improvements.
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from toy import make
from train import BATCH, Network

HERE = Path(__file__).parent


def count(found: np.ndarray, truth: np.ndarray) -> tuple[int, int, int]:
    """Objects found, all objects, false spots."""
    hit = total = false = 0
    for c in (1, 2):
        n, label = cv2.connectedComponents((truth == c).astype(np.uint8))
        size = np.bincount(label.ravel(), minlength=n)[1:]
        right = np.bincount(label[found == c], minlength=n)[1:]
        hit, total = hit + int((right * 2 >= size).sum()), total + n - 1
        n, label = cv2.connectedComponents((found == c).astype(np.uint8), connectivity=8)
        touched = np.unique(label[truth == c])
        false += n - 1 - int((touched > 0).sum())
    return hit, total, false


if __name__ == "__main__":
    x, y = make(256, 10_000)
    out = HERE / "results/objects.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for folder in ("final", "final2"):
        for file in sorted((HERE / "results" / folder).glob("*.json")):
            key = f"{folder}/{file.stem}"
            if key in results:
                continue
            info = json.loads(file.read_text())
            net = Network(info["arm"], True).cuda().eval()
            net.load_state_dict(torch.load(file.with_suffix(".pt"), map_location="cuda"))
            with torch.no_grad():
                found = torch.cat([net(p.cuda()).argmax(1) for p in x.split(BATCH)]).cpu().numpy()
            hit, total, false = np.sum([count(f, t) for f, t in zip(found, y.numpy())], axis=0)
            results[key] = {k: info[k] for k in ("arm", "frozen", "pictures", "seed")} | {"found": hit / total, "false": false / len(x), "objects": int(total)}
            out.write_text(json.dumps(results))
