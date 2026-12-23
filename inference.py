# STUDENT's UCO: 535360

# Description:
# This file should be used for performing inference on a network
# Usage: inference.py <dataset_path> <model_path>

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from dataset import CLASS_VALUES, load_image, mask_to_classes
from evaluation import average_metrics, evaluate, predict, vote_segments
from PIL import Image
from results import CV_RESULTS, run_info, save_json, save_overview, update_table
from training import TrainingConfig, get_device, load_config, make_network, val_transform


# declaration for this function should not be changed
@torch.no_grad()  # do not calculate the gradients
def inference(dataset_path: Path, model_path: Path) -> None:
    """Performs inference on the given dataset using the specified model.

    Args:
        dataset_path: Path to the dataset. The function processes all PNG images in
            this directory (optionally recursively in its subdirectories).
        model_path: Path to the model file.

    Saves:
        predictions (average of 8 views + voting, see evaluation.py) to 'output_predictions' folder. The files can be
            saved in a flat structure with the same name as the input file.
        metrics (only for a model from cv.py and images with masks) to eval_<model>_<dataset>.json next to the model
            and pictures with an error map to images/<dataset>_<id>.jpg there.
    """
    dataset_path, model_path = Path(dataset_path), Path(model_path)
    output_dir = Path("output_predictions")
    output_dir.mkdir(exist_ok=True)
    device = get_device()
    print("Computing with {}!".format(device))

    # a model from cv.py has its config next to it, a model from training.py uses the current one
    from_cv = (model_path.parent / CV_RESULTS).exists()
    config = load_config(model_path.parent) if from_cv else TrainingConfig()
    net = make_network(config, pretrained=False).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    transform = val_transform(config)

    # RAVIR: masks live in training_masks/ under the same name as the image, the test split has none
    image_paths = sorted(p for p in dataset_path.rglob("*.png") if p.parent.name != "training_masks")
    print(f"Predicting {len(image_paths)} images...")
    metrics = {}  # image id -> metrics
    for path in image_paths:
        width, height = Image.open(path).size
        x = transform(image=load_image(path, config.image_size))["image"][None].to(device)  # [1, 3, H, W]
        prob, prob_average = predict(net, x, (height, width))  # at the original resolution
        final = vote_segments(prob_average)  # [H, W]: 0 background, 1 artery, 2 vein
        # saved in the RAVIR format: 0 background, 128 artery, 255 vein
        Image.fromarray(np.array(CLASS_VALUES, dtype=np.uint8)[final]).save(output_dir / f"{path.stem}.png")

        mask_path = path.parent.parent / "training_masks" / path.name
        if mask_path.exists():
            gt = mask_to_classes(np.array(Image.open(mask_path).convert("L")))
            metrics[path.stem] = evaluate(prob, final, gt)
            if from_cv:
                save_overview(model_path.parent / "images" / f"{dataset_path.resolve().name}_{path.stem}.jpg",
                              path, gt, final, metrics[path.stem])

    if not metrics:
        print("No ground-truth masks (training_masks/*.png) found, metrics not computed.")
        return
    mean = average_metrics(metrics)
    print(f"Mean over {len(metrics)} images with ground truth (final = the saved predictions):")
    for name, value in mean.items():
        print(f"  {name:14s} {value:.4f}")
    if from_cv:
        out = model_path.parent / f"eval_{model_path.stem}_{dataset_path.resolve().name}.json"
        save_json(out, {"run": run_info(), "dataset": str(dataset_path), "mean": mean, "images": metrics})
        update_table(out.parent.parent)
        print(f"saved {out}")


# #### code below should not be changed ############################################################################
def main() -> None:
    parser = ArgumentParser(description="Inference script for a neural network.")
    parser.add_argument("dataset_path", type=Path, help="Path to the dataset")
    parser.add_argument("model_path", type=Path, help="Path to the model weights")
    args = parser.parse_args()
    inference(args.dataset_path, args.model_path)


if __name__ == "__main__":
    main()
