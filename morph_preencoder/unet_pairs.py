# Do the two kinds complement each other? The mean of two networks: morphology + convolution against two of the same kind.
from itertools import combinations

import numpy as np

import interpret_unet as u
import ravir_deep as r
from interpret_ravir import MASKS, numbers
from unet_table import FOLDERS, R

p = {f: u.predict(u.load(k, R / f)) for k, v in FOLDERS.items() for f in v}
rows = {"morph + morph": [], "conv + conv": [], "morph + conv": []}
for a, b in combinations(p, 2):
    kinds = sorted("conv" if "conv" in f else "morph" for f in (a, b))[::-1]
    q = [(x + y) / 2 for x, y in zip(p[a], p[b])]
    s, n = r.base.summary(q, MASKS), numbers(q)
    rows[" + ".join(kinds)].append([s["plain"], s["voted"], s["swapped"], n["thin_found"], n["thin_right_class"]])
print("columns: Dice, after voting, swapped, thin found, thin right class")
for k, v in rows.items():
    print(k, np.round(np.mean(v, 0), 3), "voted of the pairs", np.round([x[1] for x in v], 3))
for name, group in (("3 morph", FOLDERS["morph_unet"]), ("3 conv", FOLDERS["conv_unet"]), ("all 6", list(p))):
    q = [np.mean([p[f][i] for f in group], 0) for i in range(4)]
    s, n = r.base.summary(q, MASKS), numbers(q)
    print(name, s, {k: round(v, 3) for k, v in n.items()})
