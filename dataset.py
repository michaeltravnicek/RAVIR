# STUDENT's UCO: 000000

# Description:
# This file should contain custom dataset class. The class should subclass the torch.utils.data.Dataset.

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

CLASS_VALUES = (0, 128, 255)  # RAVIR mask values of background, vein, artery = class indices 0, 1, 2
CLASS_NAMES = ("background", "vein", "artery")
NUM_CLASSES = len(CLASS_VALUES)


def mask_to_classes(mask: np.ndarray) -> np.ndarray:
    """RAVIR mask (0 / 128 / 255) -> class indices (0 background, 1 vein, 2 artery)."""
    return np.searchsorted(CLASS_VALUES, mask).astype(np.uint8)


class SampleDataset(Dataset[Tensor]):
    def __init__(
        self,
        dataset_path: Path,
        size: tuple[int, int] = (256, 192),
        transform: Callable | None = None,
    ) -> None:
        """Loads all images (and masks, if present) once, resized to `size`, and keeps them in memory.

        Args:
            dataset_path: RAVIR folder with `training_images/<id>.png` and `training_masks/<id>.png`.
            size: Target (width, height). Both should be divisible by 32 for the encoder.
            transform: Optional albumentations pipeline applied in __getitem__ to the image and mask together.
                It should end with ToTensorV2. Without it the image is only scaled to 0-1.
        """
        super().__init__()
        self.size = size
        self.transform = transform

        image_paths = sorted((Path(dataset_path) / "training_images").glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"no .png images found in {Path(dataset_path) / 'training_images'}")
        mask_paths = {p.stem: p for p in (Path(dataset_path) / "training_masks").glob("*.png")}

        self.image_ids = [p.stem for p in image_paths]
        self.has_masks = all(i in mask_paths for i in self.image_ids)

        # uint8 caches: images [N, H, W, 3], masks [N, H, W] with class indices 0 / 1 / 2
        self.images = np.stack(
            [np.array(Image.open(p).convert("RGB").resize(size, Image.Resampling.BILINEAR)) for p in image_paths]
        )
        self.masks = None
        if self.has_masks:
            self.masks = np.stack(
                [mask_to_classes(np.array(Image.open(mask_paths[i]).convert("L").resize(size, Image.Resampling.NEAREST)))
                 for i in self.image_ids]
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tensor | tuple[Tensor, Tensor]:
        image = self.images[idx]  # uint8 [H, W, 3]
        mask = None if self.masks is None else self.masks[idx]  # uint8 [H, W], class indices

        if self.transform is not None:
            out = self.transform(image=image) if mask is None else self.transform(image=image, mask=mask)
            image, mask = out["image"], out.get("mask")  # tensors [3, H, W] and [H, W]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255
            mask = None if mask is None else torch.from_numpy(mask)

        if mask is None:
            return image
        return image, mask.long()  # [H, W] class indices, as F.cross_entropy expects
