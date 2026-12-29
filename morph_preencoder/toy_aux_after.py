# The auxiliary output on the generated pictures: ten seeds against morph4, conv4 and none0 from results/final4. -> results/aux_numbers.json
import json
from pathlib import Path

import numpy as np

R = Path(__file__).parent / "results"
read = lambda pattern: {(j := json.loads(f.read_text()))["seed"]: j for f in R.glob(pattern)}
runs = {v: read(f"final4/{v}_0_16_*.json") for v in ("none0", "conv4", "morph4")} | {v: read(f"aux_final/{v}_[0-9]_*.json") for v in ("morph4+auxloss", "morph4+aux", "conv4+aux")}
objects = json.loads((R / "objects_final4.json").read_text())
dice = {v: np.array([d[s]["dice"] for s in range(10)]) for v, d in runs.items()}
out = {}
for v, d in runs.items():
    o = [q for q in objects if q["arm"] == v] if "aux" not in v else [d[s]["objects"] for s in range(10)]
    out[v] = {"dice": dice[v].tolist(), "mean": float(dice[v].mean()), "found": float(np.mean([q["found"] for q in o])), "false": float(np.mean([q["false"] for q in o]))}
    if "aux" in v:
        w = np.array([d[s]["own"]["dice"] for s in range(10)])
        dice[v + " (own)"] = w
        out[v] |= {"own": {"dice": w.tolist(), "mean": float(w.mean()), "found": float(np.mean([d[s]["own"]["found"] for s in range(10)])), "false": float(np.mean([d[s]["own"]["false"] for s in range(10)]))}}
        if "mix" in d[0]:
            out[v]["mix"] = float(np.mean([np.abs(d[s]["mix"]).mean() for s in range(10)]))
    print(v, {k: (np.round(q, 4).tolist() if not isinstance(q, dict) else {a: np.round(b, 3).tolist() for a, b in q.items()}) for k, q in out[v].items()})
for a, b in (("morph4+auxloss", "morph4"), ("morph4+aux", "morph4"), ("morph4+aux", "morph4+auxloss"), ("morph4+aux", "conv4+aux"), ("conv4+aux", "conv4"), ("morph4+aux (own)", "conv4+aux (own)"),
             ("morph4+aux (own)", "none0"), ("morph4+aux", "morph4+aux (own)"), ("conv4+aux", "morph4")):
    d = dice[a] - dice[b]
    out[f"{a} : {b}"] = {"mean": float(d.mean()), "better": int((d > 0).sum())}
    print(f"{a} : {b}  {d.mean():+.4f}  {(d > 0).sum()} of 10")
print("check: morph4 seed 0 again", [round(json.loads(f.read_text())["dice"], 4) for f in (R / "aux_check_final").glob("*.json")], "earlier", round(dice["morph4"][0], 4))
(R / "aux_numbers.json").write_text(json.dumps(out, indent=1))
