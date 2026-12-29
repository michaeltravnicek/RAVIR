# cv.py for fold 1 with another seed of the network and the augmentations, the split stays the same.
#   python unet_cv.py morph_unet 1
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import training

kind, seed = sys.argv[1], int(sys.argv[2])
training.SEED = seed
sys.argv = ["cv.py", str(ROOT / "RAVIR Dataset/train_cv"), "--out", str(ROOT / f"cv_runs/9_{kind}_fold1_seed{seed}"), "--folds", "1", "--set",
            f"encoder={kind}", "image_size=512", "channels=gray", "learning_rate=1e-3", "epochs=800", "patience=40", "cldice_weight=0.2"]
runpy.run_path(str(ROOT / "cv.py"), run_name="__main__")
