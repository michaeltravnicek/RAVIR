# Description:
# Loss for artery / vein segmentation (classes 0 background, 1 artery, 2 vein): cross-entropy + Dice + clDice.
# clDice (Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation",
# CVPR 2021) compares vessel centre lines, so it penalises broken (disconnected) vessels, which plain Dice barely does.

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SKELETON_ITERATIONS = 20  # at least the radius of the thickest vessel in pixels (16 px at 768x768, 20 when zoomed)


def soft_erode(x: Tensor) -> Tensor:
    """Differentiable erosion: min over a 3x3 cross (min pooling = -max pooling of -x)."""
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_dilate(x: Tensor) -> Tensor:
    return F.max_pool2d(x, 3, 1, 1)


def soft_skeleton(x: Tensor, iterations: int = SKELETON_ITERATIONS) -> Tensor:
    """Differentiable skeleton (centre lines) of probability maps [B, C, H, W], every channel separately.
    Each iteration erodes by 1 px and keeps what an opening would remove."""
    skeleton = F.relu(x - soft_dilate(soft_erode(x)))
    for _ in range(iterations):
        x = soft_erode(x)
        delta = F.relu(x - soft_dilate(soft_erode(x)))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


class SegmentationLoss(nn.Module):
    """CE + dice_weight * (1 - Dice) + cldice_weight * (1 - clDice).

    Dice and clDice are computed for artery and vein separately and averaged; the background is left out, it is
    87 % of the pixels and its Dice would be close to 1 anyway.
    clDice: how much of the predicted skeleton lies inside the GT vessels (precision) and how much of the
    GT skeleton is covered by the prediction (sensitivity). A gap in a predicted vessel leaves a piece of
    the GT skeleton uncovered, so the loss grows even though only a few pixels are missing.
    """

    def __init__(self, dice_weight: float, cldice_weight: float, iterations: int = SKELETON_ITERATIONS):
        super().__init__()
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight
        self.iterations = iterations

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """logits [B, C, H, W], target [B, H, W] with class indices."""
        loss = F.cross_entropy(logits, target)
        # probabilities and one-hot GT of the vessel classes only (channel 0 = background is dropped)
        prob = torch.softmax(logits, dim=1)[:, 1:]
        onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()[:, 1:]
        dims = (0, 2, 3)  # sum over batch and pixels -> one value per class
        eps = 1.0  # smoothing, avoids 0/0
        if self.dice_weight:
            dice = (2 * (prob * onehot).sum(dims) + eps) / (prob.sum(dims) + onehot.sum(dims) + eps)
            loss = loss + self.dice_weight * (1 - dice.mean())
        if self.cldice_weight:
            skel_pred = soft_skeleton(prob, self.iterations)
            skel_true = soft_skeleton(onehot, self.iterations)
            precision = ((skel_pred * onehot).sum(dims) + eps) / (skel_pred.sum(dims) + eps)
            sensitivity = ((skel_true * prob).sum(dims) + eps) / (skel_true.sum(dims) + eps)
            cldice = 2 * precision * sensitivity / (precision + sensitivity)
            loss = loss + self.cldice_weight * (1 - cldice.mean())
        return loss
