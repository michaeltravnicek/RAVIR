# The learning rate of the blocks from the tuning pictures (mean of two seeds) and the jobs of the final comparison.
import json
from pathlib import Path

R = Path(__file__).parent / "results"
rows = [json.loads(f.read_text()) for f in (R / "aux_tune").glob("*.json")]
assert len(rows) == 12, len(rows)
jobs = ["morph4 0.002 0 aux_check_final"]
best = {}
for v in ("morph4+aux", "morph4+auxloss", "conv4+aux"):
    m = {b: sum(r["dice"] for r in rows if r["arm"] == v and r["block_lr"] == b) / 2 for b in (0.002, 0.01)}
    best[v] = max(m, key=m.get)
    print(v, {k: round(q, 4) for k, q in m.items()}, "->", best[v])
jobs += [f"{v} {b} {s} aux_final" for s in range(10) for v, b in best.items()]
(R / "jobs_aux_final.txt").write_text("\n".join(jobs) + "\n")
