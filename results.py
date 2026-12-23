# Description:
# Bookkeeping of experiments, used by cv.py and inference.py. Everything about one experiment is in its folder:
#   cv_runs/<experiment>/cv_results.json                   config, git commit, folds (losses, metrics of every image), summary
#   cv_runs/<experiment>/eval_<model>_<dataset>.json       metrics from inference.py, e.g. eval_final_model_own_test.json
#   cv_runs/<experiment>/images/<fold or dataset>_<id>.jpg  image, GT, prediction and error map, see save_overview()
#   cv_runs/experiments.csv                                one row per experiment, rebuilt from the JSON files above
# JSON files and the table are tracked by git; images, models and TensorBoard logs are not (see .gitignore).

import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CV_RESULTS = "cv_results.json"
TEST_RESULTS = "eval_final_model_own_test.json"
WHITE, RED, BLUE = (255, 255, 255), (255, 50, 50), (40, 110, 255)
CLASS_COLORS = np.array([(0, 0, 0), RED, BLUE], dtype=np.uint8)  # background, artery, vein
ERROR_COLORS = {"correct": (120, 120, 120), "artery/vein swapped": (255, 220, 0), "missed": (255, 0, 200),
                "extra": (0, 220, 220)}


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def save_overview(path: Path, image_path: Path, gt: np.ndarray, pred: np.ndarray, metrics: dict[str, float]) -> None:
    """One picture to see what works and what does not: image, GT, prediction and error map (2 x 2 panels).
    `gt` and `pred` are class-index maps at the full resolution, `metrics` are from evaluate()."""
    found = (gt > 0) & (pred > 0)
    masks = {"correct": found & (gt == pred), "artery/vein swapped": found & (gt != pred),
             "missed": (gt > 0) & (pred == 0), "extra": (gt == 0) & (pred > 0)}
    errors = np.zeros((*gt.shape, 3), dtype=np.uint8)
    for name, mask in masks.items():
        errors[mask] = ERROR_COLORS[name]

    title = (f"{image_path.stem}  Dice A/V {metrics['dice']:.3f}, final {metrics['dice_final']:.3f}, "
             f"vessels {metrics['dice_vessel']:.2f}")
    classes = [("artery", RED), ("vein", BLUE)]
    panels = [(np.array(Image.open(image_path).convert("RGB")), [(title, WHITE)]),
              (CLASS_COLORS[gt], [("ground truth:", WHITE), *classes]),
              (CLASS_COLORS[pred], [("prediction:", WHITE), *classes]),
              (errors, list(ERROR_COLORS.items()))]
    tiles = []
    for picture, caption in panels:
        header = np.zeros((36, picture.shape[1], 3), dtype=np.uint8)  # captions above the panel, not over vessels
        x = 8
        for text, color in caption:
            cv2.putText(header, text, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
            x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] + 16
        tiles.append(np.pad(np.vstack([header, picture]), ((0, 6), (0, 6), (0, 0)), constant_values=70))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(path, quality=90, subsampling=0)


def run_info() -> dict:
    """When and with which version of the code the run was made."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()

    return {"date": datetime.now().isoformat(timespec="seconds"),
            "git_commit": git("rev-parse", "--short", "HEAD"),
            # code changed since that commit = the commit alone does not reproduce the run
            "uncommitted_code": bool(git("status", "--porcelain", "--", "*.py"))}


def check_split(dataset_path: Path) -> None:
    """Stops when the same picture is present twice, in the training data or in own_test/ next to it (compared by
    content: IR_Case_011 and IR_Case_022 are one picture with two names)."""
    seen: dict[str, Path] = {}
    for folder in dict.fromkeys([dataset_path, dataset_path.parent / "own_test"]):
        for path in sorted((folder / "training_images").glob("*.png")):
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen:
                raise SystemExit(f"Data error: the same picture twice (data leak): {seen[digest]} and {path}")
            seen[digest] = path


def update_table(runs_dir: Path) -> None:
    """Rebuilds experiments.csv from the JSON files of all finished experiments in `runs_dir`."""
    rows = []
    for path in sorted(runs_dir.glob(f"*/{CV_RESULTS}")):
        data = json.loads(path.read_text())
        if "summary" not in data:  # interrupted or still running
            continue
        summary, test_path = data["summary"], path.parent / TEST_RESULTS
        row = {"experiment": path.parent.name, "date": data["run"]["date"], "git_commit": data["run"]["git_commit"]}
        for name in ("dice", "dice_final", "swapped", "swapped_final", "dice_artery", "dice_vein", "dice_vessel"):
            row[name] = round(summary[name]["mean"], 4) if name in summary else ""  # baseline has no "final"
        row["median_best_epoch"] = summary["median_best_epoch"]
        row["own_test_dice_final"] = (
            round(json.loads(test_path.read_text())["mean"]["dice_final"], 4) if test_path.exists() else "")
        rows.append(row | data["config"])
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))  # older experiments have other config fields
    with open(runs_dir / "experiments.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
