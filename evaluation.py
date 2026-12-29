# Description:
# From a trained network to the final class map and its metrics, the same for cv.py and inference.py:
#   1. predict():        average of 4 mirrored views of the image
#   2. vote_segments():  every vessel segment (piece between branchings) gets one class, artery or vein
#   3. evaluate():       metrics against the ground truth

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize
from torch import Tensor

NEIGHBOURS = np.ones((3, 3), dtype=int)


def class_dice(pred, target, cls) -> float:
    """Dice of one class between two class-index maps (numpy arrays or torch tensors)."""
    p, t = pred == cls, target == cls
    return float(2 * (p & t).sum() / max(int(p.sum() + t.sum()), 1))


def mean_dice(pred, target) -> float:
    """Mean of artery and vein Dice, the RAVIR challenge metric."""
    return (class_dice(pred, target, 1) + class_dice(pred, target, 2)) / 2


def swapped_share(pred: np.ndarray, gt: np.ndarray) -> float:
    """Share of the correctly found vessel pixels that have the other class (artery instead of vein or vice versa)."""
    found = (pred > 0) & (gt > 0)
    return float((pred[found] != gt[found]).mean()) if found.any() else 0.0


@torch.no_grad()
def predict(net, x: Tensor, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities [3, H, W] at the resolution `size` (height, width) for one square input x [1, 3, h, h]:
    of the plain prediction, and averaged over 4 views (original, mirrored horizontally, vertically and both).
    The network makes different mistakes in every view, so the average is more reliable. Only views similar to the
    training images make sense: they are mirrored, but never rotated by 90 degrees, see AUGMENT in training.py."""
    net.eval()
    views = []
    for axes in ((), (3,), (2,), (2, 3)):
        logits = net(x.flip(axes) if axes else x)
        views.append(logits.flip(axes) if axes else logits)  # back to the original position
    plain = F.interpolate(views[0], size=size, mode="bilinear", align_corners=False).softmax(dim=1)
    average = torch.stack([logits.softmax(dim=1) for logits in views]).mean(dim=0)
    average = F.interpolate(average, size=size, mode="bilinear", align_corners=False)
    return plain[0].cpu().numpy(), average[0].cpu().numpy()


def label_segments(vessels: np.ndarray) -> np.ndarray:
    """Splits a binary vessel mask [H, W] into segments: 0 = background, 1..n = segment number of every vessel pixel.
    The centre lines are cut at branchings and crossings, every vessel pixel belongs to the nearest piece."""
    skeleton = skeletonize(vessels)
    n_neighbours = ndimage.convolve(skeleton.astype(int), NEIGHBOURS, mode="constant") - 1
    junctions = ndimage.binary_dilation(skeleton & (n_neighbours >= 3), NEIGHBOURS)
    pieces, n = ndimage.label(skeleton & ~junctions, NEIGHBOURS)
    if n == 0:  # no vessel, or only specks smaller than a junction
        return ndimage.label(vessels, NEIGHBOURS)[0]
    nearest = ndimage.distance_transform_edt(pieces == 0, return_distances=False, return_indices=True)
    return np.where(vessels, pieces[tuple(nearest)], 0)


def vote_segments(prob: np.ndarray, power: int = 1) -> np.ndarray:
    """Probabilities [3, H, W] (background, artery, vein) -> class map [H, W] in which every segment has one class,
    the one with the higher sum of probabilities. Which pixels are vessels does not change, only artery / vein.
    `power` > 1: a pixel votes with (difference of the probabilities) ^ power, so the certain pixels decide."""
    segments = label_segments(prob.argmax(axis=0) > 0)
    if power == 1:
        artery = np.bincount(segments.ravel(), prob[1].ravel())
        vein = np.bincount(segments.ravel(), prob[2].ravel())
    else:
        difference = prob[2] - prob[1]
        artery = 0
        vein = np.bincount(segments.ravel(), (np.sign(difference) * np.abs(difference) ** power).ravel())
    return np.where(segments > 0, np.where(vein > artery, 2, 1)[segments], 0)


def evaluate(prob: np.ndarray, final: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Metrics of one image. "final" = after averaging 4 views and voting, the others are of the plain prediction."""
    pred = prob.argmax(axis=0)
    return {
        "dice": mean_dice(pred, gt),
        "dice_final": mean_dice(final, gt),
        "swapped": swapped_share(pred, gt),
        "swapped_final": swapped_share(final, gt),
        "dice_artery": class_dice(pred, gt, 1),
        "dice_vein": class_dice(pred, gt, 2),
        "dice_vessel": class_dice(pred > 0, gt > 0, True),  # artery + vein against the background
    }


def average_metrics(images: dict[str, dict]) -> dict[str, float]:
    """Mean of every metric over images, `images` = image id -> result of evaluate()."""
    names = next(iter(images.values()))
    return {name: float(np.mean([metrics[name] for metrics in images.values()])) for name in names}
