# Table of the final runs: Dice of every arm, the paired differences from morph_conv and the success condition.
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SETTINGS = ((1, 16), (1, 2048), (0, 16), (0, 2048))
ARMS = ("none", "fixed", "morph", "morph_conv", "conv")


def load(folder: str = "final") -> dict:
    """(arm, frozen, pictures) -> {seed: result}"""
    runs = {}
    for file in sorted((HERE / "results" / folder).glob("*.json")):
        d = json.loads(file.read_text())
        runs.setdefault((d["arm"], d["frozen"], d["pictures"]), {})[d["seed"]] = d
    return runs


def compare(a: dict, b: dict, key: str = "dice") -> dict:
    """Paired by seeds, a - b. passed: better in all 5 seeds, or the average is over twice the deviation."""
    d = np.array([a[s][key] - b[s][key] for s in sorted(a) if s in b])
    return {"mean": d.mean(), "sd": d.std(ddof=1), "wins": int((d > 0).sum()), "n": len(d),
            "passed": bool(len(d) == 5 and ((d > 0).all() or d.mean() > 2 * d.std(ddof=1)))}


if __name__ == "__main__":
    runs = load()
    for frozen, pictures in SETTINGS:
        print("frozen" if frozen else "fine-tuned", pictures)
        arms = [k[0] for k in runs if k[1:] == (frozen, pictures)]
        for arm in arms:
            v = [r["dice"] for r in runs[arm, frozen, pictures].values()]
            print(f"   {arm:16} {np.mean(v):.4f} sd {np.std(v, ddof=1):.4f}", [round(x, 3) for x in v])
        for proposal in sys.argv[1:] or ["morph_conv"]:
            for other in arms:
                if proposal in arms and other != proposal:
                    c = compare(runs[proposal, frozen, pictures], runs[other, frozen, pictures])
                    print(f"      {proposal} - {other:12} {c['mean']:+.4f} sd {c['sd']:.4f} wins {c['wins']}/{c['n']} passed {c['passed']}")
