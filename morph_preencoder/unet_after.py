# After all six trainings: answers of every network on the held-out pictures (thin vessels too) and their mean over the seeds.
import json
from pathlib import Path

import numpy as np

import interpret_unet as u
from interpret_ravir import different, numbers
from unet_table import FOLDERS, R

rows, answers = {}, {}
for kind, folders in FOLDERS.items():
    for f in folders:
        answers[f] = u.predict(u.load(kind, R / f))
        rows[f] = numbers(answers[f])
        print(f, {k: round(v, 3) for k, v in rows[f].items()})
    print(kind, "mean", {k: round(float(np.mean([rows[f][k] for f in folders])), 3) for k in rows[f]})
names = [f for v in FOLDERS.values() for f in v]
pairs = {(a, b): different(answers[a], answers[b]) for i, a in enumerate(names) for b in names[i + 1:]}
same = [v for (a, b), v in pairs.items() if ("morph" in a) == ("morph" in b)]
print("different vessel pixels: same kind, other seed %.3f, morphology against convolution %.3f" % (np.mean(same), np.mean([v for v in pairs.values() if v not in same])))
(u.OUT / "six.json").write_text(json.dumps(rows, indent=1))
