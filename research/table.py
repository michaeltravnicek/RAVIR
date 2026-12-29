# Prints all results of research/finetune.py: Dice after voting, alone and averaged with our two older networks.
import json
from pathlib import Path

rows = sorted(Path(__file__).parent.glob("results/*.json"), key=lambda p: p.stat().st_mtime)
print(f"{'name':28s} folds    alone   (ref)   +ours   (ref)  swapped vessels")
for path in rows:
    r = json.loads(path.read_text())
    a, b, c, d = (r[k]["voted"] for k in ("alone", "reference_alone", "with_ours", "reference_with_ours"))
    folds = "".join(map(str, r["args"]["folds"]))
    print(f"{path.stem:28s} {folds:6s} {a:.4f}  {b:.4f}  {c:.4f}  {d:.4f}  {r['with_ours']['swapped']:.4f}  {r['with_ours']['vessels']:.4f}")
