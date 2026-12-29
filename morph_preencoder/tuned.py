# Average Dice of the tuning runs and the chosen learning rates. `chosen()` is used for the final jobs.
import glob
import json
from pathlib import Path

HERE = Path(__file__).parent


def table(folder: str = "tune") -> dict:
    runs = {}
    for file in glob.glob(str(HERE / "results" / folder / "*.json")):
        d = json.loads(Path(file).read_text())
        runs.setdefault((d["arm"], d["frozen"], d["pictures"]), {}).setdefault((d["lr"], d["block_lr"]), []).append(d["dice"])
    return runs


def chosen(folder: str = "tune") -> dict:
    return {k: max(v, key=lambda c: sum(v[c]) / len(v[c])) for k, v in table(folder).items()}


if __name__ == "__main__":
    best = chosen()
    for key, options in sorted(table().items()):
        print(*key)
        for c in sorted(options):
            print("   ", c, [round(v, 3) for v in options[c]], "<-- chosen" if c == best[key] else "")
