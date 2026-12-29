# Description:
# A simple picture (gray rectangles and circles, white dots, black dots, thin lines) and the three right answers for it.
# The fourth task, mixed, has pictures with only white or only black dots and lines. The white ones should be opened,
# the black ones closed, so one network has to recognize what it is looking at.
# The fifth task, both, has white noise on one side of a random straight line and black noise on the other. The white side
# should be opened and the black side closed, so one choice for the whole picture cannot be right.
# The network only ever sees the pairs picture -> answer, never the name of the operation.
# The answers are computed by OpenCV, independently of the operations in network.py.

import cv2
import numpy as np
import torch
from torch import Tensor

SIZE = 64
ELEMENT = (np.add.outer(abs(np.arange(-2, 3)), abs(np.arange(-2, 3))) <= 2).astype(np.uint8)  # diamond, 13 pixels
EDGE = np.outer([1, 2, 3, 2, 1], [-1, -2, 0, 2, 1]).astype(np.float32) / 9  # reacts to vertical edges
BLUR = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]).astype(np.float32) / 256


def picture(rng: np.random.Generator, noise: tuple[float, ...] = (1.0, 0.0) * 2) -> np.ndarray:
    """`noise` are the gray values of the dots and lines (1 = white, 0 = black), a line and 12 dots for each."""
    image = np.full((SIZE, SIZE), rng.uniform(0.2, 0.4), np.float32)
    for _ in range(rng.integers(3, 7)):
        gray, (x, y) = rng.uniform(0.4, 0.8), map(int, rng.integers(0, SIZE, 2))
        if rng.random() < 0.5:
            cv2.circle(image, (x, y), int(rng.integers(5, 14)), gray, -1)
        else:
            w, h = map(int, rng.integers(8, 28, 2))
            cv2.rectangle(image, (x, y), (x + w, y + h), gray, -1)
    return add_noise(image, rng, noise)


def add_noise(image: np.ndarray, rng: np.random.Generator, noise: tuple[float, ...]) -> np.ndarray:
    """Thin lines and dots, the opening removes the white ones and the closing the black ones."""
    image = image.copy()
    for value in noise:
        a, b = (tuple(map(int, rng.integers(0, SIZE, 2))) for _ in range(2))
        cv2.line(image, a, b, value, 1)
        for x, y in rng.integers(0, SIZE - 2, (12, 2)):
            s = rng.integers(1, 4)
            image[y:y + s, x:x + s] = value
    return image


def opening(image: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, ELEMENT)


def closing(image: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, ELEMENT)


def two_layer_cnn(image: np.ndarray) -> np.ndarray:
    """Convolution, ReLU, convolution with fixed weights: vertical edges from dark to bright, then blurred."""
    edges = np.maximum(cv2.filter2D(image, -1, EDGE, borderType=cv2.BORDER_REPLICATE), 0)
    return cv2.filter2D(edges, -1, BLUR, borderType=cv2.BORDER_REPLICATE)


TASKS = {"opening": opening, "closing": closing, "cnn": two_layer_cnn}


NOISES = ("white", "black")  # in the task mixed even pictures have white noise and odd ones black


def split_picture(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Task both: the picture, the right answer and where the noise is white. A strip of 6 pixels around the line has no
    noise and no answer (nan, not counted in the error), because there the second operation reaches to the other side,
    where the first one was different, and no two layers could do it exactly."""
    clean = picture(rng, ())
    angle, (cx, cy) = rng.uniform(0, 2 * np.pi), rng.uniform(SIZE * 0.35, SIZE * 0.65, 2)
    y, x = np.mgrid[:SIZE, :SIZE]
    distance = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
    white = np.where(distance > 3, add_noise(clean, rng, (1.0,) * 4), clean)
    black = np.where(distance < -3, add_noise(clean, rng, (0.0,) * 4), clean)
    side = distance > 0
    answer = np.where(side, opening(white), closing(black))
    answer[abs(distance) <= 3] = np.nan
    return np.where(side, white, black), answer, side


def white_side(task: str, n: int, rng: np.random.Generator) -> Tensor:
    """Which pixels of batch(task, n, rng) have white noise around them, only for the evaluation."""
    if task == "both":
        return torch.from_numpy(np.stack([split_picture(rng)[2] for _ in range(n)]))[:, None]
    return (torch.arange(n) % 2 == 0)[:, None, None, None].expand(n, 1, SIZE, SIZE)


def batch(task: str, n: int, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
    if task == "mixed":
        images = [picture(rng, (1.0 - i % 2,) * 4) for i in range(n)]
        pairs = (images, [(opening, closing)[i % 2](image) for i, image in enumerate(images)])
    elif task == "both":
        pairs = tuple(zip(*[split_picture(rng)[:2] for _ in range(n)]))
    else:
        images = [picture(rng) for _ in range(n)]
        pairs = (images, [TASKS[task](image) for image in images])
    return tuple(torch.from_numpy(np.stack(part))[:, None] for part in pairs)
