# Paired comparison of the finished small U-Nets: Dice after voting, thin vessels found, share of swapped pixels. Runs on the processor.
import json
import sys
from pathlib import Path

import numpy as np

import interpret_ravir as I

D = Path(__file__).parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "ravir_small")
if "test" in D.name:  # trained on all 18 pictures, compared on own_test
    b = I.r.base
    I.MASKS = [np.asarray(m) for m in b.SampleDataset(b.DATA.parent / "own_test", 768, b.val_transform(b.TrainingConfig(image_size=768))).masks]
    I.THIN = [I.thin_line(m) for m in I.MASKS]
V = ("none0", "conv4", "morph4", "conv4+aux", "morph4+aux", "morph4+aux+thin", "morph4+aux+hint", "conv4+aux+thin+hint", "morph4+aux+thin+hint", "conv4+pyramid", "morph4+pyramid")
R = {}
for f in (f for f in D.glob("*.json") if f.with_suffix(".npz").exists()):
    r = json.loads(f.read_text())
    n = I.numbers([a.astype(np.float32) for a in np.load(f.with_suffix(".npz"))["prob"]])
    R[r["variant"], r["seed"]] = {"voted": r["prob"]["voted"], "thin": n["thin_found"], "right": n["thin_right_class"], "false": n["false_share"], "swapped": r["prob"]["swapped"]}
S = (42, 1, 2, 3, 4)
for v in V:
    x = [R[v, s] for s in S if (v, s) in R]
    if x:
        print(f"{v:22}{len(x)}  " + "  ".join(f"{k} {np.mean([y[k] for y in x]):.4f}" for k in x[0]))
print()
for a, b in (("conv4", "none0"), ("morph4", "none0"), ("morph4", "conv4"), ("conv4+aux", "conv4"), ("morph4+aux", "morph4"), ("morph4+aux", "conv4"), ("morph4+aux", "conv4+aux"),
             ("morph4+aux+thin", "morph4+aux"), ("morph4+aux+hint", "morph4+aux"), ("morph4+aux+thin+hint", "conv4+aux+thin+hint"), ("morph4+pyramid", "morph4"), ("morph4+pyramid", "conv4+pyramid")):
    s = [s for s in S if (a, s) in R and (b, s) in R]
    for k in ("voted", "thin", "swapped") if s else ():
        d = np.array([R[a, i][k] - R[b, i][k] for i in s])
        print(f"{a + ' - ' + b:44}{k:8} mean {d.mean():+.4f}  higher {(d > 0).sum()}/{len(d)}  {np.round(d, 4).tolist()}")
