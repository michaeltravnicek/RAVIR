# Description:
# 5-fold cross-validation and final training. A small extension of training.py: the config, transforms,
# network and fit() come from there, only the split into folds, metrics per fold and the final training are new.
# Diagram of the procedure: cv_schema.png
#
# Usage (one folder per experiment, set the experiment in TrainingConfig in training.py):
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/dice             # 5 folds, every fold a new network
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/dice --final     # all images, epochs = median best epoch
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/baseline --evaluate   # only recompute metrics of fold*.pt
#   tensorboard --logdir cv_runs                                         # compare experiments, http://localhost:6006
#   python inference.py "RAVIR Dataset/own_test" cv_runs/dice/final_model.pt    # once, at the very end

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import SampleDataset, mask_to_classes
from inference import class_dice, count_components
from training import (TRANSFORMS_TRAIN, TRANSFORMS_VAL, TrainingConfig, build_model, fit, get_device,
                      plot_learning_curves, train)

OUT = Path("cv_runs/experiment")  # set by --out
CLASS_COLORS = np.array([[0, 0, 0], [40, 110, 255], [255, 50, 50]], dtype=np.uint8)  # background, vein, artery


def folds(n_images: int):
    """(fold number from 1, (train indices, val indices)), the same split in every experiment."""
    return enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n_images)), start=1)


@torch.no_grad()
def evaluate_per_image(net, dataset, indices, dataset_path, device, writer) -> dict[str, dict]:
    """Dice per class, Dice of vessels as a whole and number of vessel pieces at the full resolution
    (as in inference.py). Writes two images of every validation image to TensorBoard:
      classes/<id>: GT | prediction, red = artery, blue = vein
      errors/<id>:  vessels as a whole, white = found, red = missed (FN), blue = extra (FP)"""
    net.eval()
    scores = {}
    for i in indices:
        x, _ = dataset[i]
        image_id = dataset.image_ids[i]
        gt = mask_to_classes(np.array(Image.open(Path(dataset_path) / "training_masks" / f"{image_id}.png")))
        logits = F.interpolate(net(x[None].to(device)), size=gt.shape, mode="bilinear", align_corners=False)
        pred = logits[0].argmax(dim=0).cpu().numpy()
        dice_vein, dice_artery = class_dice(pred, gt, 1), class_dice(pred, gt, 2)
        scores[image_id] = {
            "dice": (dice_vein + dice_artery) / 2, "dice_vein": dice_vein, "dice_artery": dice_artery,
            "dice_vessel": class_dice(pred > 0, gt > 0, True),
            "components": count_components(pred > 0), "components_gt": count_components(gt > 0),
        }
        writer.add_image(f"classes/{image_id}", np.hstack([CLASS_COLORS[gt], CLASS_COLORS[pred]]), dataformats="HWC")
        error_map = np.stack([gt > 0, (pred > 0) & (gt > 0), pred > 0], axis=-1).astype(np.uint8) * 255
        writer.add_image(f"errors/{image_id}", error_map, dataformats="HWC")
    return scores


def fold_result(fold: int, best_epoch: int, scores: dict[str, dict]) -> dict:
    def mean(key: str) -> float:
        return float(np.mean([s[key] for s in scores.values()]))

    result = {
        "fold": fold, "best_epoch": best_epoch,
        "dice_mean": mean("dice"), "dice_vein_mean": mean("dice_vein"), "dice_artery_mean": mean("dice_artery"),
        "dice_vessel_mean": mean("dice_vessel"),
        "components_error_mean": float(np.mean([abs(s["components"] - s["components_gt"]) for s in scores.values()])),
        "images": scores,
    }
    print(f"fold {fold}: best epoch {best_epoch}, Dice A/V {result['dice_mean']:.4f} "
          f"(artery {result['dice_artery_mean']:.4f}, vein {result['dice_vein_mean']:.4f}), "
          f"vessels {result['dice_vessel_mean']:.4f}, |components - GT| {result['components_error_mean']:.1f}")
    return result


def summarize(results: list[dict], config: TrainingConfig, dataset_path: Path) -> None:
    """Prints mean ± std over folds, saves cv_results.json and one row of the TensorBoard HPARAMS table."""
    json.dump({"config": vars(config), "folds": results}, open(OUT / "cv_results.json", "w"), indent=2)
    metrics = {}
    print()
    for key, name in [("dice_mean", "Dice A/V"), ("dice_artery_mean", "Dice artery"), ("dice_vein_mean", "Dice vein"),
                      ("dice_vessel_mean", "Dice vessels"), ("components_error_mean", "|components - GT|")]:
        values = [r[key] for r in results]
        metrics[f"cv/{key.removesuffix('_mean')}"] = float(np.mean(values))
        print(f"{name:18s} {np.mean(values):.4f} ± {np.std(values):.4f} (mean ± std over folds)")
    epochs = int(np.median([r["best_epoch"] for r in results]))
    print(f"median best epoch: {epochs} -> final training: python cv.py {dataset_path} --out {OUT} --final")

    hparams = {"experiment": OUT.name, **{k: str(v) if isinstance(v, tuple) else v for k, v in vars(config).items()}}
    with SummaryWriter(OUT / "summary") as writer:
        writer.add_hparams(hparams, metrics, run_name=".")


def cross_validation(dataset_path: Path, config: TrainingConfig, device: torch.device) -> None:
    train_full = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_TRAIN)
    val_full = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_VAL)

    results = []
    for fold, (train_idx, val_idx) in folds(len(train_full)):
        print(f"\n=== fold {fold}/5 | val: {[train_full.image_ids[i] for i in val_idx]}")
        net, optimizer, loss = build_model(config, device)  # new network for every fold
        train_dl = DataLoader(Subset(train_full, train_idx), batch_size=config.batch_size, shuffle=True,
                              num_workers=config.num_workers)
        val_dl = DataLoader(Subset(val_full, val_idx), batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers)

        model_path = OUT / f"fold{fold}.pt"
        with SummaryWriter(OUT / f"fold{fold}") as writer:  # TensorBoard run "<experiment>/fold<k>"
            train_losses, val_losses = fit(net, config.batch_size, config.epochs, train_dl, val_dl, loss,
                                           optimizer, device, model_path=model_path, patience=config.patience,
                                           writer=writer)
            plot_learning_curves(train_losses, val_losses, OUT / f"fold{fold}_curves.png")

            net.load_state_dict(torch.load(model_path, map_location=device))  # best epoch, not the last one
            scores = evaluate_per_image(net, val_full, val_idx, dataset_path, device, writer)
        results.append(fold_result(fold, int(np.argmin(val_losses)) + 1, scores))
        json.dump({"config": vars(config), "folds": results}, open(OUT / "cv_results.json", "w"), indent=2)

    summarize(results, config, dataset_path)


def evaluate_saved(dataset_path: Path, config: TrainingConfig, device: torch.device) -> None:
    """No training: recomputes the metrics of fold models trained earlier (e.g. before the metrics existed).
    TrainingConfig must be the one the models were trained with."""
    old = json.load(open(OUT / "cv_results.json"))
    best_epochs = [r["best_epoch"] for r in (old["folds"] if isinstance(old, dict) else old)]
    val_full = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_VAL)

    results = []
    for fold, (_, val_idx) in folds(len(val_full)):
        net = build_model(config, device)[0]
        net.load_state_dict(torch.load(OUT / f"fold{fold}.pt", map_location=device))
        with SummaryWriter(OUT / f"fold{fold}") as writer:
            scores = evaluate_per_image(net, val_full, val_idx, dataset_path, device, writer)
        results.append(fold_result(fold, best_epochs[fold - 1], scores))
    summarize(results, config, dataset_path)


def final_training(dataset_path: Path, config: TrainingConfig, device: torch.device) -> None:
    """All images, no validation, fixed number of epochs = median best epoch from the cross-validation."""
    results = json.load(open(OUT / "cv_results.json"))
    epochs = int(np.median([r["best_epoch"] for r in results["folds"]]))
    print(f"final training on all images, {epochs} epochs")

    dataset = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_TRAIN)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    net, optimizer, loss = build_model(config, device)
    for epoch in range(epochs):
        print(f"Epoch {epoch}, train loss: {train(net, dataloader, loss, device, optimizer):.5f}")
    torch.save(net.state_dict(), OUT / "final_model.pt")
    print(f"saved {OUT / 'final_model.pt'}")


if __name__ == "__main__":
    parser = ArgumentParser(description="5-fold cross-validation and final training.")
    parser.add_argument("dataset_path", type=Path, help="RAVIR folder with training_images/ and training_masks/")
    parser.add_argument("--out", type=Path, required=True,
                        help="output folder of this experiment, e.g. cv_runs/av_dice (a new name for every experiment)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true", help="final training on all images")
    mode.add_argument("--evaluate", action="store_true", help="only recompute metrics of the saved fold models")
    args = parser.parse_args()

    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Computing with {device}!")
    run = final_training if args.final else evaluate_saved if args.evaluate else cross_validation
    run(args.dataset_path, TrainingConfig(), device)
