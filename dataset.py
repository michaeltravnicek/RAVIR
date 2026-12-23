# STUDENT's UCO: 000000

# Description:
# This file should contain custom dataset class. The class should subclass the torch.utils.data.Dataset.

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

CLASS_VALUES = (0, 128, 255)  # RAVIR mask values of background, artery, vein = class indices 0, 1, 2
NUM_CLASSES = len(CLASS_VALUES)


def mask_to_classes(mask: np.ndarray) -> np.ndarray:
    """RAVIR mask (0 / 128 / 255) -> class indices (0 background, 1 artery, 2 vein)."""
    return np.searchsorted(CLASS_VALUES, mask).astype(np.uint8)


def load_image(path: Path, size: int) -> np.ndarray:
    """uint8 [size, size, 3], the gray image is stored three times because the encoder expects RGB."""
    return np.array(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def vessel_channels(image: np.ndarray, **_) -> np.ndarray:
    """Gray image stored as RGB, uint8 [H, W, 3] -> three views of it: original, CLAHE (evened local contrast) and black
    top-hat (closing - image: only dark structures narrower than the element stay, i.e. vessels without background)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    size = round(31 * gray.shape[0] / 512) | 1  # wider than the widest vessel (21 px at 512x512), odd number
    tophat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return np.dstack([gray, clahe, tophat])


class SampleDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, dataset_path: Path, size: int, transform: A.Compose) -> None:
        """Loads all images and masks once, resized to `size` x `size`, and keeps them in memory.

        Args:
            dataset_path: RAVIR folder with `training_images/<id>.png` and `training_masks/<id>.png`.
            size: Has to be divisible by 32 for the encoder.
            transform: Applied to the image and mask together, ends with ToTensorV2.
        """
        super().__init__()
        self.transform = transform
        image_paths = sorted((Path(dataset_path) / "training_images").glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"no .png images found in {Path(dataset_path) / 'training_images'}")

        self.image_ids = [p.stem for p in image_paths]
        self.images = [load_image(p, size) for p in image_paths]
        self.masks = []  # uint8 [size, size] with class indices 0 / 1 / 2
        for image_id in self.image_ids:
            mask = Image.open(Path(dataset_path) / "training_masks" / f"{image_id}.png").convert("L")
            self.masks.append(mask_to_classes(np.array(mask.resize((size, size), Image.Resampling.NEAREST))))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        out = self.transform(image=self.images[idx], mask=self.masks[idx])
        return out["image"], out["mask"].long()  # [3, H, W] and [H, W] class indices, as F.cross_entropy expects
