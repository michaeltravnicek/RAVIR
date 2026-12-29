# Fold 1, three seeds of the morphological network and of the same network with convolutions.
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent / "cv_runs"
FOLDERS = {"morph_unet": ["9_morph_unet", "9_morph_unet_fold1_seed1", "9_morph_unet_fold1_seed2"], "conv_unet": [f"9_conv_unet_fold1_seed{s}" for s in (42, 1, 2)]}
if __name__ == "__main__":
    for kind, folders in FOLDERS.items():
        rows = [json.loads((R / f / "cv_results.json").read_text())["folds"][0] for f in folders if (R / f / "cv_results.json").exists()]
        rows = [[r[k + "_mean"] for k in ("dice", "dice_final", "swapped_final", "dice_vessel")] + [r["best_epoch"], r["minutes"]] for r in rows]
        print(kind, "columns: Dice, Dice after voting, swapped, vessels, best epoch, minutes")
        print(np.round(rows, 4), "mean", np.mean(rows, 0).round(4))
