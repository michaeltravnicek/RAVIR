# STUDENT's UCO: 535360

# Description:
# This file should be used for performing inference on a network
# Usage: inference.py <dataset_path> <model_path>

from argparse import ArgumentParser
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from dataset import CLASS_VALUES, NUM_CLASSES, mask_to_classes
from network import DResUnet
from PIL import Image

IMAGE_SIZE = (256, 256)  # (width, height)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_COMPONENT_PX = 10  # smaller pieces are ignored when counting (GT masks contain 1-3 px annotation specks)


def count_components(mask: np.ndarray, min_size: int = MIN_COMPONENT_PX) -> int:
    """Number of connected vessel pieces (8-connectivity) with at least `min_size` pixels.
    Vessels should be continuous, so a prediction with many more pieces than the GT has broken vessels."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_size).sum())  # row 0 is the background


def class_dice(pred, target, cls) -> float:
    """Dice of one class between two class-index maps (numpy arrays or torch tensors).
    For vessels as a whole (comparable with the binary baseline): class_dice(pred > 0, target > 0, True)."""
    p, t = pred == cls, target == cls
    return float(2 * (p & t).sum() / max(int(p.sum() + t.sum()), 1))


# declaration for this function should not be changed
@torch.no_grad()  # do not calculate the gradients
def inference(dataset_path: Path, model_path: Path) -> None:
    """Performs inference on the given dataset using the specified model.

    Args:
        dataset_path: Path to the dataset. The function processes all PNG images in
            this directory (optionally recursively in its subdirectories).
        model_path: Path to the model file.

    Saves:
        predictions to 'output_predictions' folder. The files can be saved in a flat
            structure with the same name as the input file.
    """
    output_dir = Path("output_predictions")
    output_dir.mkdir(exist_ok=True)

    # Check for available GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Computing with {}!".format(device))

    # loading the model (no pretrained weights needed, the trained ones are loaded below)
    model = DResUnet(pretrained=False, out_channels=NUM_CLASSES).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    transforms = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    # RAVIR: masks live in training_masks/ under the same name as the image, so skip that folder here
    image_paths = sorted(
        p for p in Path(dataset_path).rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.parent.name != "training_masks"
    )
    print(f"Predicting {len(image_paths)} images...")

    # ground truth only exists for the train split (the test split has no masks)
    gt_paths = {p.stem: p for p in Path(dataset_path).rglob("training_masks/*.png")}
    metrics: list[tuple] = []

    for path in image_paths:
        image = Image.open(path).convert("RGB")
        width, height = image.size
        resized = np.array(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR))  # as in SampleDataset
        x = transforms(image=resized)["image"].unsqueeze(0).to(device)  # [1, 3, H, W]

        logits = model(x)  # [1, NUM_CLASSES, H, W]
        # back to the original resolution, then the most probable class of every pixel
        logits = F.interpolate(logits, size=(height, width), mode="bilinear", align_corners=False)
        classes = logits[0].argmax(dim=0).cpu().numpy()  # [H, W]: 0 background, 1 vein, 2 artery

        if path.stem in gt_paths:
            gt_classes = mask_to_classes(np.array(Image.open(gt_paths[path.stem]).convert("L")))
            dice_vein, dice_artery = class_dice(classes, gt_classes, 1), class_dice(classes, gt_classes, 2)
            # binary metrics of vessels as a whole (vein + artery), comparable with the binary baseline
            mask, gt = classes > 0, gt_classes > 0
            tp = np.sum(mask & gt)
            fn = np.sum(~mask & gt)
            fp = np.sum(mask & ~gt)
            tn = np.sum(~mask & ~gt)
            accuracy    = (tp + tn) / (tp + tn + fp + fn)
            sensitivity = tp / (tp + fn)
            specificity = tn / (tn + fp)
            jaccard     = tp / (tp + fp + fn)
            dice        = 2 * tp / (2 * tp + fp + fn)
            components, components_gt = count_components(mask), count_components(gt)

            metrics.append((dice_artery, dice_vein, accuracy, sensitivity, specificity, jaccard, dice,
                            components, components_gt, abs(components - components_gt)))

        # saved in the RAVIR format: 0 background, 128 vein, 255 artery
        Image.fromarray(np.array(CLASS_VALUES, dtype=np.uint8)[classes]).save(output_dir / f"{path.stem}.png")

    if metrics:
        (art_mean, vein_mean, acc_mean, sen_mean, spe_mean, jac_mean, dic_mean,
         comp_mean, comp_gt_mean, comp_err) = np.mean(metrics, axis=0)
        print(f"Metrics on {len(metrics)} images with ground truth (mean over images):")
        print(f"  dice artery: {art_mean:.4f}")
        print(f"  dice vein:   {vein_mean:.4f}")
        print(f"  dice A/V:    {(art_mean + vein_mean) / 2:.4f}  (mean of the two, the RAVIR challenge metric)")
        print("Vessels as a whole (vein + artery vs background):")
        print(f"  accuracy:    {acc_mean:.4f}")
        print(f"  sensitivity: {sen_mean:.4f}")
        print(f"  specificity: {spe_mean:.4f}")
        print(f"  jaccard:     {jac_mean:.4f}")
        print(f"  dice:        {dic_mean:.4f}")
        print(f"  components (>= {MIN_COMPONENT_PX} px): prediction {comp_mean:.1f}, GT {comp_gt_mean:.1f}, "
              f"mean |difference| {comp_err:.1f}")
    else:
        print("No ground-truth masks (training_masks/*.png) found in the dataset folder, accuracy not computed.")


# #### code below should not be changed ############################################################################
def main() -> None:
    parser = ArgumentParser(description="Inference script for a neural network.")
    parser.add_argument("dataset_path", type=Path, help="Path to the dataset")
    parser.add_argument("model_path", type=Path, help="Path to the model weights")
    args = parser.parse_args()
    inference(args.dataset_path, args.model_path)


if __name__ == "__main__":
    main()
