# The 256x256 crop of the four held-out pictures with the most thin vessels (at most 6 pixels wide). Chosen only by the mask.
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

import ravir_deep as r

HERE, SIZE, THIN = Path(__file__).parent, 256, 6
val = r.base.SampleDataset(r.base.DATA, 768, r.base.val_transform(r.base.TrainingConfig(encoder="sloctolyzer", image_size=768)))


def thin_line(mask: np.ndarray) -> np.ndarray:
    """Centre lines of the vessels at most THIN pixels wide."""
    vessel = (mask > 0).astype(np.uint8)
    return skeletonize(vessel > 0) & (2 * cv2.distanceTransform(vessel, cv2.DIST_L2, 5) <= THIN)


if __name__ == "__main__":
    best = []
    for i in (0, 1, 5, 8):
        mask = np.asarray(val.masks[i])
        thin, vessel = thin_line(mask), mask > 0
        length = cv2.boxFilter(thin.astype(np.float32), -1, (SIZE, SIZE), normalize=False, anchor=(0, 0))[: 768 - SIZE + 1, : 768 - SIZE + 1]
        y, x = np.unravel_index(length.argmax(), length.shape)
        both = [int((mask[y:y + SIZE, x:x + SIZE] == c).sum()) for c in (1, 2)]
        best.append((float(length.max()), i, int(y), int(x), both))
        print(i, "crop", (y, x), "thin pixels", length.max(), "all centre line", (skeletonize(vessel)[y:y + SIZE, x:x + SIZE]).sum(), "artery/vein pixels", both)
    _, i, y, x, _ = max(best)
    (HERE / "results/ravir_crop.json").write_text(json.dumps({"picture": i, "y": y, "x": x, "all": best}))
