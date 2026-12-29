# RAVIR, one split: results of the three networks by seeds and how much the block changed the picture.
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load() -> dict:
    runs = {}
    for file in sorted((HERE / "results/ravir").glob("*.json")):
        d = json.loads(file.read_text())
        runs.setdefault(d["args"]["variant"], {})[d["args"]["seed"]] = d
    return runs


if __name__ == "__main__":
    for name, seeds in load().items():
        for where in ("alone", "with_ours"):
            for key in ("voted", "plain", "vessels", "swapped"):
                v = [seeds[s][where][key] for s in (42, 1, 2) if s in seeds]
                print(f"{name:8} {where:10} {key:8} {np.mean(v):.4f}", v)
