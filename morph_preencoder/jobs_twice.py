# Jobs of the second experiment: tuning (tune3) and the final runs (final3).
import sys
from pathlib import Path

from tuned import chosen

SIZES = [int(v) for v in sys.argv[2:]]
MANY = SIZES == [2048]  # shorter because of the time: without the arm `all` and with 6 instead of 9 learning rates, for every arm
ARMS = ("again", "error", "random", "blur") + (() if MANY else ("all",))
AGAIN = (0.003, 0.006, 0.01, 0.02, 0.03, 0.05) if MANY else (0.001, 0.002, 0.003, 0.006, 0.01, 0.02, 0.03, 0.04, 0.05)
if sys.argv[1] == "stage1":
    lines = [f"stage1 {n} {seed} 0 0 stage1" for seed in (100, 101, *range(10)) for n in SIZES]
elif sys.argv[1] == "tune3":
    lines = [f"{arm} {n} {seed} {lr} {b} tune3" for n in SIZES for seed in (100, 101) for arm in ARMS
             for lr, b in ([(v, 0) for v in AGAIN] if arm == "again"
                           else [(lr, b) for lr in ((0.02, 0.05) if MANY else (0.005, 0.02, 0.05)) for b in (0.003, 0.01, 0.03)])]
else:
    best = chosen("tune3")
    lines = [f"{arm} {n} {seed} {best[arm, 1, n][0]} {best[arm, 1, n][1]} final3" for n in SIZES for seed in range(10) for arm in ARMS]
(Path(__file__).parent / f"results/jobs_{sys.argv[1]}.txt").write_text("\n".join(lines) + "\n")
print(sys.argv[1], len(lines))
