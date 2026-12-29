# Jobs of the third part: screening on the tuning pictures, 16 pictures, the encoder is fine-tuned.
from pathlib import Path

BLOCKS = ["conv0+tree", "morph1", "conv1", "morph2", "conv2", "morph4", "conv4", "morph2+tree", "conv2+tree", "choice2", "gated2",
          "morph2+skip", "conv2+skip", "morph8", "conv8"]
lines = []
for seed in (100, 101):
    for v in ("none0", "none0+paste"):
        lines += [f"{v} 0 16 {seed} {lr} 0 tune4" for lr in ("0.03", "0.06")]
    for v in BLOCKS:
        lines += [f"{v} 0 16 {seed} 0.03 {b} tune4" for b in ("0.002", "0.01")]
(Path(__file__).parent / "results/jobs_tune4.txt").write_text("\n".join(lines) + "\n")
print(len(lines))
