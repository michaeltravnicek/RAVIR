# Description:
# The best prediction from the trained networks: average of several networks and image sizes, then voting of segments.
#   1. one network of every experiment in EXPERIMENTS (they make different mistakes, so the average is better)
#   2. every network sees the image in 5 sizes and 4 mirrored views
#   3. every vessel segment gets one class, the certain pixels decide, see vote_segments() in evaluation.py
#
# Usage:
#   python ensemble.py "RAVIR Dataset/train_cv" --cv      # cross-validation: an image is predicted only by the models
#                                                         # which have not seen it in the training
#   python ensemble.py "RAVIR Dataset/own_test"           # new images: final models, trained on all images
#                                                         # (first run cv.py --final for every experiment)
# Saves predictions (0 / 128 / 255) to ensemble_predictions/<dataset>/ and, if there are masks, metrics to
# cv_runs/ensemble/eval_<dataset>.json and pictures with an error map to cv_runs/ensemble/images/.

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import CLASS_VALUES, load_image, mask_to_classes
from evaluation import average_metrics, evaluate, predict, vote_segments
from results import CV_RESULTS, run_info, save_json, save_overview
from training import get_device, load_config, make_network, val_transform

RUNS = Path("cv_runs")
EXPERIMENTS = ("3_augment_loss", "4_channels")
SIZES = (448, 512, 576, 640, 768)
POWER = 3  # weight of the certain pixels in the voting


def load_models(device: torch.device, folds: bool) -> list[tuple]:
    """(network, transform, image ids) of every experiment: the final model with the images it was trained on, or with
    `folds` the 5 models of the cross-validation with their validation images."""
    models = []
    for name in EXPERIMENTS:
        config = load_config(RUNS / name)
        data = json.loads((RUNS / name / CV_RESULTS).read_text())
        if not folds and "final" not in data:
            raise SystemExit(f"{name} has no final model, first run cv.py --final for it")
        files = [(f"fold{f['fold']}.pt", f["images"]) for f in data["folds"]] if folds else [
            ("final_model.pt", data["final"]["images"])]
        for file, images in files:
            net = make_network(config, pretrained=False).to(device).eval()
            net.load_state_dict(torch.load(RUNS / name / file, map_location=device))
            models.append((net, val_transform(config), set(images)))
    return models


def predict_ensemble(models: list[tuple], path: Path, device: torch.device) -> np.ndarray:
    """Average probabilities [3, H, W] of all models and sizes at the original resolution of the image."""
    width, height = Image.open(path).size
    total = np.zeros((3, height, width), dtype=np.float32)
    for size in SIZES:
        image = load_image(path, size)
        for net, transform, _ in models:
            x = transform(image=image)["image"][None].to(device)
            total += predict(net, x, (height, width))[1]  # already averaged over 4 mirrored views
    return total / (len(SIZES) * len(models))


def main() -> None:
    parser = ArgumentParser(description="Prediction by an ensemble of the cross-validation models.")
    parser.add_argument("dataset_path", type=Path, help="folder with PNG images, masks in training_masks/ are optional")
    parser.add_argument("--cv", action="store_true", help="every image only by the models which have not seen it")
    args = parser.parse_args()
    device = get_device()
    models, name = load_models(device, args.cv), args.dataset_path.resolve().name
    output = Path("ensemble_predictions") / name
    output.mkdir(parents=True, exist_ok=True)

    metrics = {}
    for path in sorted(p for p in args.dataset_path.rglob("*.png") if p.parent.name != "training_masks"):
        used = [model for model in models if path.stem in model[2]] if args.cv else models
        if args.cv and len(used) != len(EXPERIMENTS):
            raise SystemExit(f"{path.stem} is not a validation image of every experiment, use it without --cv")
        if not args.cv and any(path.stem in model[2] for model in models):
            raise SystemExit(f"{path.stem} was in the training of these models, use --cv")
        prob = predict_ensemble(used, path, device)
        final = vote_segments(prob, POWER)
        Image.fromarray(np.array(CLASS_VALUES, dtype=np.uint8)[final]).save(output / f"{path.stem}.png")

        mask_path = path.parent.parent / "training_masks" / path.name
        if mask_path.exists():
            gt = mask_to_classes(np.array(Image.open(mask_path).convert("L")))
            metrics[path.stem] = evaluate(prob, final, gt)
            save_overview(RUNS / "ensemble/images" / f"{name}_{path.stem}.jpg", path, gt, final, metrics[path.stem])
            print(f"{path.stem}: Dice {metrics[path.stem]['dice_final']:.4f}")
    print(f"saved {output}")
    if metrics:
        mean = average_metrics(metrics)
        print(f"mean of {len(metrics)} images: Dice before voting {mean['dice']:.4f}, final {mean['dice_final']:.4f}, "
              f"swapped {mean['swapped']:.1%} -> {mean['swapped_final']:.1%}")
        settings = {"experiments": EXPERIMENTS, "sizes": SIZES, "power": POWER, "cv": args.cv}
        save_json(RUNS / "ensemble" / f"eval_{name}.json",
                  {"run": run_info(), "settings": settings, "mean": mean, "images": metrics})


if __name__ == "__main__":
    main()
