# Finished trainings of the small U-Net so far, by variant and seed.
import json
from pathlib import Path

import numpy as np

rows = [json.loads(f.read_text()) for f in (Path(__file__).parent / "results/ravir_small").glob("*.json")]
for v in ("none0", "morph4", "conv4", "morph4+aux", "morph4+aux+thin", "morph4+aux+hint", "morph4+aux+thin+hint", "conv4+aux", "conv4+aux+thin+hint"):
    d = {r["seed"]: r for r in rows if r["variant"] == v}
    if d:
        q = lambda part, key: [d[s][part][key] if s in d and part in d[s] else None for s in (42, 1, 2, 3, 4)]
        print(f"{v:22}", len(d), "voted", q("prob", "voted"), "mean %.3f" % np.mean([x for x in q("prob", "voted") if x]), "swapped", q("prob", "swapped"), "vessels", q("prob", "vessels"),
              "nomap", q("nomap", "voted"), "s", [r["scales"][-1] for r in d.values()], "min", [r["minutes"] for r in d.values()])
