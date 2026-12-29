# Makes the lists of jobs: final runs with the chosen learning rates, tuning and final runs of the improvements.
import sys
from pathlib import Path

from tuned import chosen

HERE = Path(__file__).parent
IMPROVED = ("none+skip", "conv+skip", "morph_conv+skip", "blur_conv")
step = sys.argv[1]
if step == "final":
    lines = [f"{arm} {f} {n} {seed} {lr} {b} final" for f, n in ((1, 16), (1, 2048), (0, 16), (0, 2048)) for seed in range(10 if f else 5)
             for arm in ("none", "morph_conv", "conv", "morph", "fixed") for lr, b in [chosen()[arm, f, n]]]
elif step == "tune2":  # none+skip has no block, so it gets six values of lr as none
    lines = [f"{arm} 1 {n} {seed} {lr} {b} tune2" for n in (16, 2048) for seed in (100, 101) for arm in IMPROVED
             for lr, b in ([(v, 0) for v in (0.003, 0.006, 0.01, 0.02, 0.03, 0.06)] if arm == "none+skip"
                           else [(lr, b) for lr in (0.02, 0.05) for b in (0.003, 0.01, 0.03)])]
else:
    best = chosen("tune2")
    lines = [f"{arm} 1 {n} {seed} {best[arm, 1, n][0]} {best[arm, 1, n][1]} final2" for n in (16, 2048) for seed in range(5)
             for arm in IMPROVED]
(HERE / f"results/jobs_{step}.txt").write_text("\n".join(lines) + "\n")
print(step, len(lines))
