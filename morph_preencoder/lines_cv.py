# As unet_cv.py, but the first level of the network has lines (lines.py). encoder in cv_results.json is morph_unet / conv_unet, the folder says "lines".
#   python lines_cv.py morph_unet 1
import runpy
import sys
from pathlib import Path

import lines  # adds the root of the project to the path
import morph_network
import training

ROOT = Path(__file__).resolve().parent.parent
morph_network.MorphUNet = lines.LineUNet  # make_network() in training.py takes it from here
kind, seed, extra = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
training.SEED = seed
out = ROOT / f"cv_runs/9_{kind}_lines_fold1_seed{seed}"
if extra:  # a short trial, for example epochs=3
    out = Path(extra.pop())
sys.argv = ["cv.py", str(ROOT / "RAVIR Dataset/train_cv"), "--out", str(out), "--folds", "1", "--set", f"encoder={kind}", "image_size=512",
            "channels=gray", "learning_rate=1e-3", "epochs=800", "patience=40", "cldice_weight=0.2", *extra]
runpy.run_path(str(ROOT / "cv.py"), run_name="__main__")
