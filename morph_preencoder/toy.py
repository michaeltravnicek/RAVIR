# Description:
# Pictures for the test of the morphological pre-encoder: weak small bright and dark objects (2 to 4 pixels) on a
# structured background. Classes: 0 background, 1 small bright object, 2 small dark object.
# Not objects: large shapes with the same contrast, long thin lines (a top-hat reacts to them as well), a slow change of
# brightness, texture and noise. The mask is drawn by the generator, no morphological operation makes it.

import cv2
import numpy as np
import torch
from torch import Tensor

SIZE = 128
CONTRAST = (0.10, 0.22)
NOISE = 0.03


def small_object(rng: np.random.Generator) -> np.ndarray:
    """Rectangle or ellipse of 2 to 4 pixels in each direction."""
    h, w = rng.integers(2, 5, 2)
    if rng.random() < 0.5 or min(h, w) < 3:
        return np.ones((h, w), bool)
    y, x = np.mgrid[:h, :w]
    return ((y - (h - 1) / 2) / (h / 2)) ** 2 + ((x - (w - 1) / 2) / (w / 2)) ** 2 <= 1.01


def picture(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Picture, mask and parts (only for the interpretation): 1 borders of large shapes, 2 thin lines, 3 objects."""
    texture = cv2.GaussianBlur(rng.standard_normal((SIZE, SIZE)).astype(np.float32), (0, 0), rng.uniform(4, 10))
    slow = cv2.GaussianBlur(rng.standard_normal((SIZE, SIZE)).astype(np.float32), (0, 0), 25)
    image = 0.5 + 0.05 * texture / texture.std() + 0.08 * slow / slow.std()
    sign = lambda: rng.choice([-1, 1]) * rng.uniform(*CONTRAST)
    parts = np.zeros((SIZE, SIZE), np.uint8)
    for _ in range(rng.integers(6, 11)):  # large shapes
        shape = np.zeros((SIZE, SIZE), np.uint8)
        center = tuple(map(int, rng.integers(0, SIZE, 2)))
        if rng.random() < 0.5:
            cv2.ellipse(shape, center, tuple(map(int, rng.integers(6, 18, 2))), float(rng.uniform(0, 180)), 0, 360, 1, -1)
        else:
            box = cv2.boxPoints((center, tuple(map(float, rng.uniform(10, 34, 2))), float(rng.uniform(0, 180))))
            cv2.fillPoly(shape, [box.astype(np.int32)], 1)
        image = image + sign() * shape
        parts[cv2.dilate(shape, np.ones((3, 3))) != cv2.erode(shape, np.ones((3, 3)))] = 1
    for _ in range(rng.integers(2, 5)):  # thin lines
        shape = np.zeros((SIZE, SIZE), np.uint8)
        a, b = (tuple(map(int, rng.integers(0, SIZE, 2))) for _ in range(2))
        cv2.line(shape, a, b, 1, int(rng.integers(1, 4)))
        image = image + sign() * shape
        parts[shape > 0] = 2
    mask, taken = np.zeros((SIZE, SIZE), np.uint8), np.zeros((SIZE, SIZE), bool)
    for i in range(rng.integers(10, 21)):
        spot = small_object(rng)
        h, w = spot.shape
        y, x = rng.integers(3, SIZE - 8, 2)
        if taken[y - 2:y + h + 2, x - 2:x + w + 2].any():
            continue
        taken[y:y + h, x:x + w] = True
        kind = i % 2 + 1
        image[y:y + h, x:x + w] += spot * rng.uniform(*CONTRAST) * (1 if kind == 1 else -1)
        mask[y:y + h, x:x + w][spot] = kind
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.5) + NOISE * rng.standard_normal((SIZE, SIZE))
    parts[mask > 0] = 3
    return image.clip(0, 1).astype(np.float32), mask, parts


def make(n: int, seed: int, with_parts: bool = False) -> tuple[Tensor, ...]:
    """Pictures [n, 1, H, W] from 0 to 1 and masks [n, H, W]."""
    rng = np.random.default_rng(seed)
    images, masks, parts = zip(*(picture(rng) for _ in range(n)))
    result = torch.from_numpy(np.stack(images))[:, None], torch.from_numpy(np.stack(masks)).long()
    return (*result, torch.from_numpy(np.stack(parts))) if with_parts else result
