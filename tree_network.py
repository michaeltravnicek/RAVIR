# Description:
# Segmentation by a neural network on a morphological tree. The max-tree describes the image by its connected components:
# a node is one component of the pixels brighter than some level, its parent is the larger component at a lower level.
# Vessels are dark, so the image is first inverted and its uneven background removed; a vessel is then a branch of the tree.
#   1. build_tree():  max-tree of the image and attributes of every node (size, shape, contrast, position)
#   2. TreeLayer:     every node learns from its parent, from its whole subtree and from all its ancestors, so information
#                     goes along a whole vessel in one step, no matter how long it is
#   3. TreeNet:       a pixel is classified from its node and from the brightness around it
# There are no convolutions with learned weights. The comparison is the same network without the tree ("pixel_net").
#
# Usage:
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/10_tree_net --set encoder=tree_net learning_rate=2e-3
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/10_pixel_net --set encoder=pixel_net learning_rate=2e-3

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import cv2
import higra as hg
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

ATTRIBUTES = 18  # see node_attributes()
SCALES = (1, 2, 4, 8, 16)  # widths of the Gaussians for the brightness around a pixel, see pixel_features()


@dataclasses.dataclass
class Tree:
    """Nodes are in depth-first order: the subtree of node i are the nodes i, i + 1, ..., i + size[i] - 1. Sums over
    subtrees and over ancestors are then only differences of cumulative sums, without any loop over the tree."""
    parent: Tensor  # [N], the root is node 0 and its own parent
    size: Tensor  # [N] number of nodes in the subtree
    depth: Tensor  # [N] number of ancestors including the node itself
    pixels: Tensor  # [N] number of pixels which belong directly to the node and not to its descendants
    node: Tensor  # [H * W] the smallest node of every pixel
    attributes: Tensor  # [N, ATTRIBUTES]

    def to(self, device) -> "Tree":
        return Tree(*(getattr(self, field.name).to(device) for field in dataclasses.fields(self)))

    def subtree_sum(self, x: Tensor) -> Tensor:
        total = F.pad(x.double().cumsum(0), (0, 0, 1, 0))  # double: a difference of two large sums
        start = torch.arange(len(x), device=x.device)
        return (total[start + self.size] - total[start]).to(x.dtype)

    def ancestor_sum(self, x: Tensor) -> Tensor:
        """Sum over the node and all its ancestors: x is added at the start of its subtree and subtracted behind it."""
        change = F.pad(x.double(), (0, 0, 0, 1))
        end = torch.arange(len(x), device=x.device) + self.size
        return change.index_add(0, end, -x.double()).cumsum(0)[:-1].to(x.dtype)

    def pixel_mean(self, x: Tensor) -> Tensor:
        """Features of pixels [H * W, C] -> their mean over the component of every node [N, C]."""
        own = x.new_zeros(len(self.size), x.shape[1]).index_add(0, self.node, x)
        area = self.subtree_sum(self.pixels[:, None].to(x.dtype))
        return self.subtree_sum(own) / area


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Dark vessels -> bright ones on an even background, uint8: difference from the surroundings divided by the local
    contrast. With perfectly classified nodes, the tree of the image itself could reach a Dice of only 0.65, 0.76 now."""
    scale = gray.shape[0] / 768

    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma * scale)

    gray = gray.astype(np.float32)
    background = blur(gray, 12)
    contrast = np.sqrt(blur((gray - background) ** 2, 24)) + 0.012 * 255
    x = (background - blur(gray, 1)) / contrast
    low, high = np.percentile(x, [0.1, 99.9])
    return (np.clip((x - low) / (high - low + 1e-6), 0, 1) * 255).astype(np.uint8)


def node_attributes(tree, level: np.ndarray, gray: np.ndarray, leaves: int) -> np.ndarray:
    """Attributes of all nodes [N, ATTRIBUTES], scaled roughly to -3 ... 3. `leaves` = pixels, the first nodes of `tree`."""
    h, w = gray.shape
    y, x = (v.ravel().astype(np.float64) for v in np.mgrid[0:h, 0:w])
    y, x = y / h - 0.5, x / w - 0.5

    def total(values):  # sum over the pixels of every component
        return hg.accumulate_sequential(tree, values, hg.Accumulators.sum)[leaves:]

    area = total(np.ones(h * w))
    cy, cx = total(y) / area, total(x) / area
    pixel = 1 / (12 * h * w)  # variance inside one pixel, so that a line 1 px wide does not have zero width
    yy, xx, xy = total(y * y) / area - cy ** 2 + pixel, total(x * x) / area - cx ** 2 + pixel, total(x * y) / area - cx * cy
    root = np.sqrt(((yy - xx) / 2) ** 2 + xy ** 2)
    major, minor = np.maximum((yy + xx) / 2 + root, pixel), np.maximum((yy + xx) / 2 - root, pixel)
    g = gray.ravel() / 255.0
    mean = total(g) / area
    std = np.sqrt(np.maximum(total(g * g) / area - mean ** 2, 0))
    levels = level / 255.0
    top = hg.accumulate_sequential(tree, levels[:leaves], hg.Accumulators.max)[leaves:]
    levels, parent = levels[leaves:], tree.parents()[leaves:] - leaves
    length = np.sqrt(12 * major)  # of a rectangle with the same moments, 1 = the image
    return np.stack([
        np.log(area) / 3 - 2, np.log(area[parent] / area),
        levels * 4 - 2, (top - levels) * 4, (levels - levels[parent]) * 20,
        mean * 4 - 2, std * 10, (mean - mean[parent]) * 10,
        cy * 4, cx * 4, np.hypot(cy, cx) * 4,
        np.log(major / minor) / 2, np.log(length) + 2, np.log(area / (h * w) / length) + 4,  # elongation, length, width
        root * 0 + (yy - xx) / (2 * root + pixel), xy / (root + pixel),  # direction as cos and sin of the double angle
        np.log(area / (h * w) / (12 * np.sqrt(major * minor))), np.log(area * minor * w * h) / 6,  # filling, thickness
    ], axis=1).astype(np.float32)


def build_tree(image: np.ndarray, gray: np.ndarray) -> Tree:
    """Max-tree of `image` (uint8, vessels bright); `gray` (uint8) is only for the attributes."""
    leaves = image.size
    tree, level = hg.component_tree_max_tree(hg.get_8_adjacency_graph(image.shape), image)
    attributes = node_attributes(tree, level.astype(np.float64), gray, leaves)
    parent = tree.parents()[leaves:] - leaves  # without the pixels
    n = len(parent)
    size = hg.accumulate_and_add_sequential(tree, np.ones(leaves + n), np.zeros(leaves), hg.Accumulators.sum)[leaves:]
    # depth-first position = position of the parent + 1 + sizes of the previous siblings
    order = np.argsort(parent[:-1], kind="stable")  # the root is the last node
    before = np.cumsum(size[order]) - size[order]
    first = np.r_[True, parent[order][1:] != parent[order][:-1]]
    offset = np.zeros(leaves + n)
    offset[leaves + order] = before - np.maximum.accumulate(np.where(first, before, 0)) + 1
    position = hg.propagate_sequential_and_accumulate(tree, offset, hg.Accumulators.sum)[leaves:].astype(np.int64)
    back = np.argsort(position)
    node = position[tree.parents()[:leaves] - leaves]
    return Tree(*(torch.from_numpy(np.ascontiguousarray(a)) for a in (
        position[parent][back], size[back].astype(np.int64), (hg.attribute_depth(tree)[leaves:] + 1)[back].astype(
            np.float32), np.bincount(node, minlength=n).astype(np.float32), node, attributes[back])))


class TreeLayer(nn.Module):
    """Every node combines its own features with those of its parent, the mean over its subtree (all smaller components
    inside it) and the mean over its ancestors (all larger components around it)."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x: Tensor, tree: Tree) -> Tensor:
        h = self.norm(x)
        subtree = tree.subtree_sum(h * tree.pixels[:, None]) / tree.subtree_sum(tree.pixels[:, None])
        ancestors = tree.ancestor_sum(h) / tree.depth[:, None]
        return x + self.mlp(torch.cat([h, h[tree.parent], subtree, ancestors], dim=1))


def pixel_features(gray: Tensor) -> Tensor:
    """Fixed features of every pixel from gray images [B, 1, H, W], 0-1, scaled roughly to -3 ... 3 -> [B, C, H, W]:
    differences between Gaussian blurs of growing width and the second derivatives which respond to lines."""
    features, previous = [], gray
    for scale in SCALES:
        sigma = scale * gray.shape[-1] / 768
        r = max(1, round(3 * sigma))
        g = torch.exp(-torch.arange(-r, r + 1, device=gray.device) ** 2 / (2 * sigma ** 2))
        g = (g / g.sum())[None, None, None]
        blurred = F.conv2d(F.pad(gray, (r, r, r, r), mode="reflect"), g)
        blurred = F.conv2d(blurred, g.transpose(2, 3))
        p = F.pad(blurred, (1, 1, 1, 1), mode="replicate")
        xx = p[..., 1:-1, 2:] - 2 * blurred + p[..., 1:-1, :-2]
        yy = p[..., 2:, 1:-1] - 2 * blurred + p[..., :-2, 1:-1]
        xy = (p[..., 2:, 2:] - p[..., 2:, :-2] - p[..., :-2, 2:] + p[..., :-2, :-2]) / 4
        root = torch.sqrt(((xx - yy) / 2) ** 2 + xy ** 2 + 1e-12)
        ridge = [(xx + yy) / 2 + root, (xx + yy) / 2 - root]
        features += [(previous - blurred) * 20, *(v * sigma ** 1.5 * 40 for v in ridge)]
        previous = blurred
    return torch.cat([*features, previous * 4 - 2], dim=1)


PIXEL_FEATURES = 3 * len(SCALES) + 1


class TreeNet(nn.Module):
    """Same input and output as DResUnet: [B, 3, H, W] (three times the same gray image) -> logits [B, 3, H, W].
    The trees are built on the processor in every call, because the augmentation changes the image every time."""

    def __init__(self, use_tree: bool = True, width: int = 64, layers: int = 4, out_channels: int = 3):
        super().__init__()
        self.use_tree = use_tree
        self.width = width
        self.embed = nn.Linear(ATTRIBUTES + PIXEL_FEATURES, width)
        self.layers = nn.ModuleList(TreeLayer(width) for _ in range(layers))
        self.pixel = nn.Sequential(nn.Linear(PIXEL_FEATURES + width + 3, 2 * width), nn.GELU(),
                                   nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, out_channels))
        self.pool = ThreadPoolExecutor(4)
        self.validation_trees: dict[bytes, Tree] = {}  # validation images are the same in every epoch

    def freeze_encoder(self, frozen: bool) -> None:
        if frozen:
            raise SystemExit("this network has no pretrained encoder, use freeze_epochs=0")

    def tree(self, gray: np.ndarray) -> Tree:
        if self.training:
            return build_tree(flatten_background(gray), gray)
        key = gray.tobytes()
        if key not in self.validation_trees:
            if len(self.validation_trees) >= 32:
                self.validation_trees.clear()
            self.validation_trees[key] = build_tree(flatten_background(gray), gray)
        return self.validation_trees[key]

    def forward(self, x: Tensor) -> Tensor:
        gray = (x[:, :1] * 0.229 + 0.485).clamp(0, 1)  # back from the ImageNet normalisation, see TO_INPUT
        b, _, h, w = gray.shape
        local = pixel_features(gray).permute(0, 2, 3, 1).reshape(b, h * w, -1)
        axes = [torch.linspace(-2, 2, n, device=x.device) for n in (h, w)]
        y, x = torch.meshgrid(*axes, indexing="ij")
        position = torch.stack([y, x, torch.hypot(y, x)], dim=-1).view(h * w, 3)
        images = (gray[:, 0] * 255).round().byte().cpu().numpy()
        trees = self.pool.map(self.tree, images) if self.use_tree else [None] * b
        out = []
        for features, tree in zip(local, trees):
            if tree is None:
                context = features.new_zeros(h * w, self.width)
            else:
                tree = tree.to(features.device)
                nodes = self.embed(torch.cat([tree.attributes, tree.pixel_mean(features)], dim=1))
                for layer in self.layers:
                    nodes = layer(nodes, tree)
                context = nodes[tree.node]
            # checkpoint: a quarter of the memory, the activations of all pixels are computed again for the gradient
            logits = checkpoint(self.pixel, torch.cat([features, context, position], dim=1), use_reentrant=False)
            out.append(logits.T.view(-1, h, w))
        return torch.stack(out)
