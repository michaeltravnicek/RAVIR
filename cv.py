# Description:
# 5-fold cross-validation and final training. The config, transforms, network and fit() come from training.py.
# Diagram of the procedure: cv_schema.png
#
# Usage (one folder per experiment, set the experiment in TrainingConfig in training.py or with --set):
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/r34                     # 5 folds, every fold a new network
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/r50 --set encoder=resnet50 epochs=300
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/r34 --final             # all images, epochs = median best epoch
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/tuned --init cv_runs/r34    # continue from the models of r34
# Two phases, random crops in the full resolution and then whole images:
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/5a_crops256 \
#       --set image_size=768 crop_size=256 crops_per_image=9 batch_size=6 freeze_epochs=10
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/5b_whole768 --init cv_runs/5a_crops256 \
#       --set image_size=768 batch_size=1 accumulation_steps=2 learning_rate=5e-5
# Enlarged images and crops mostly where thin vessels are, only the first fold:
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/8_slo_zoom --folds 1 --set encoder=sloctolyzer image_size=1152 \
#       crop_size=640 crops_per_image=3 thin_crops=0.8 batch_size=1 accumulation_steps=2 learning_rate=5e-5
# Without cross-validation, straight on all images for a fixed number of epochs (also with --init):
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/all --no-cv --set epochs=300
#   python inference.py "RAVIR Dataset/own_test" cv_runs/r34/final_model.pt     # once, at the very end
#   tensorboard --logdir cv_runs                                                # losses, http://localhost:6006
# Results: cv_runs/<experiment>/cv_results.json and the table of all experiments cv_runs/experiments.csv, see results.py

import dataclasses
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import KFold
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import SampleDataset, mask_to_classes
from evaluation import average_metrics, evaluate, predict, vote_segments
from results import CV_RESULTS, check_split, run_info, save_json, save_overview, update_table
from training import (TO_INPUT, TrainingConfig, build_model, fit, get_device, load_config, make_loader,
                      plot_learning_curves, set_seed, train, train_transform, val_transform)


def config_with(changes: list[str]) -> TrainingConfig:
    """TrainingConfig from training.py with changes from the command line, e.g. ["encoder=resnet50", "epochs=300"]."""
    types = {field.name: field.type for field in dataclasses.fields(TrainingConfig)}
    values = {}
    for change in changes:
        name, _, value = change.partition("=")
        if name not in types:
            raise SystemExit(f"--set {change}: use name=value with one of {list(types)}")
        if types[name] is bool:  # bool("false") would be True
            if value.lower() not in ("true", "false"):
                raise SystemExit(f"--set {change}: use true or false")
            values[name] = value.lower() == "true"
        else:
            values[name] = types[name](value)
    config = TrainingConfig(**values)
    if config.channels not in TO_INPUT:
        raise SystemExit(f"channels={config.channels}: use one of {list(TO_INPUT)}")
    if not 0 <= config.thin_crops <= 1 or (config.thin_crops and not config.crop_size):
        raise SystemExit("thin_crops: use 0 to 1 and only with crop_size")
    if config.encoder == "sloctolyzer" and config.channels != "gray":
        raise SystemExit("encoder=sloctolyzer needs channels=gray")
    if not 0 <= config.channel_dropout <= 1 or (config.channel_dropout > 0 and config.channels == "gray"):
        raise SystemExit("channel_dropout: use 0 to 1 and only with channels=clahe_tophat, gray has 3 equal channels")
    if config.crop_size % 32 or not 0 <= config.crop_size <= config.image_size:
        raise SystemExit(f"crop_size={config.crop_size}: use a multiple of 32 up to image_size, or 0 for whole images")
    return config


def evaluate_fold(net, dataset: SampleDataset, indices, dataset_path: Path, device, out: Path, fold: int) -> dict:
    """Metrics of every validation image at the full resolution, image id -> metrics. Also saves one picture per image
    to out/images/fold<k>_<id>.jpg."""
    images = {}
    for i in indices:
        image_id = dataset.image_ids[i]
        gt = mask_to_classes(np.array(Image.open(dataset_path / "training_masks" / f"{image_id}.png")))
        prob, prob_average = predict(net, dataset[i][0][None].to(device), gt.shape)
        final = vote_segments(prob_average)
        images[image_id] = evaluate(prob, final, gt)
        save_overview(out / "images" / f"fold{fold}_{image_id}.jpg",
                      dataset_path / "training_images" / f"{image_id}.png", gt, final, images[image_id])
    return images


def check_init(init: Path, folds: list[list[str]], config: TrainingConfig) -> None:
    """The experiment `init` needs the same network and the same validation images (`folds`: ids of every fold),
    otherwise the network would be validated on images it has already been trained on."""
    before = load_config(init)
    if (before.encoder, before.channels) != (config.encoder, config.channels):
        raise SystemExit(f"{init} has encoder={before.encoder} channels={before.channels}, set the same ones")
    finished = json.loads((init / CV_RESULTS).read_text())["folds"]
    if len(finished) < len(folds):
        raise SystemExit(f"{init} has only {len(finished)} finished folds, use --folds {len(finished)}")
    if any(set(fold["images"]) != set(ids) for fold, ids in zip(finished, folds)):
        raise SystemExit(f"{init} has different validation images")


def cross_validation(dataset_path: Path, out: Path, config: TrainingConfig, device: torch.device,
                     init: Path | None = None, n_folds: int = 5) -> None:
    """`init` = experiment whose models are trained further, None = new networks. `n_folds` < 5 = only a quick look at
    the first folds, without the mean and without a row in experiments.csv."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already contains an experiment, choose a new --out (or delete the folder yourself)")
    check_split(dataset_path)
    data = {"run": run_info(), "dataset": str(dataset_path), "config": vars(config), "folds": []}
    if init is not None:
        data["init"] = str(init)

    train_full = SampleDataset(dataset_path, config.image_size, train_transform(config))
    val_full = SampleDataset(dataset_path, config.image_size, val_transform(config))
    split = KFold(n_splits=5, shuffle=True, random_state=42).split(range(len(train_full)))  # same in every experiment
    split = list(split)[:n_folds]
    if init is not None:
        check_init(init, [[train_full.image_ids[i] for i in val_idx] for _, val_idx in split], config)
    out.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(split, start=1):
        print(f"\n=== fold {fold}/5 | val: {[train_full.image_ids[i] for i in val_idx]}")
        start = time.time()
        set_seed()
        net, optimizer, loss = build_model(config, device)  # new network for every fold
        if init is not None:
            net.load_state_dict(torch.load(init / f"fold{fold}.pt", map_location=device))
        train_dl = make_loader(Subset(train_full, train_idx), config, shuffle=True)
        val_dl = make_loader(Subset(val_full, val_idx), config, shuffle=False)
        model_path = out / f"fold{fold}.pt"
        with SummaryWriter(out / f"fold{fold}") as writer:  # TensorBoard run "<experiment>/fold<k>"
            train_losses, val_losses = fit(net, train_dl, val_dl, loss, optimizer, device, config, model_path, writer)
        plot_learning_curves(train_losses, val_losses, out / f"fold{fold}_curves.png")

        net.load_state_dict(torch.load(model_path, map_location=device))  # best epoch, not the last one
        images = evaluate_fold(net, val_full, val_idx, dataset_path, device, out, fold)
        mean, best_epoch = average_metrics(images), int(np.argmin(val_losses)) + 1
        print(f"fold {fold}: best epoch {best_epoch}, Dice A/V {mean['dice']:.4f}, final {mean['dice_final']:.4f}, "
              f"swapped {mean['swapped']:.1%} -> {mean['swapped_final']:.1%}, vessels {mean['dice_vessel']:.4f}")
        data["folds"].append({"fold": fold, "best_epoch": best_epoch, **{f"{k}_mean": v for k, v in mean.items()},
                              "images": images, "minutes": round((time.time() - start) / 60, 1),
                              "train_losses": train_losses, "val_losses": val_losses})
        save_json(out / CV_RESULTS, data)  # after every fold, so an interrupted run keeps the finished ones

    if n_folds < 5:
        print(f"\nonly {n_folds} of 5 folds were run, compare them with the same folds of other experiments")
        return
    print("\nmean ± std over folds:")
    data["summary"] = {"median_best_epoch": int(np.median([fold["best_epoch"] for fold in data["folds"]]))}
    for name in mean:
        values = [fold[f"{name}_mean"] for fold in data["folds"]]
        data["summary"][name] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        print(f"  {name:14s} {np.mean(values):.4f} ± {np.std(values):.4f}")
    save_json(out / CV_RESULTS, data)
    update_table(out.parent)
    print(f'saved {out / CV_RESULTS}, final training: python cv.py "{dataset_path}" --out "{out}" --final')


def final_training(dataset_path: Path, out: Path, device: torch.device) -> None:
    """All images, no validation, the config of the cross-validation and the median of its best epochs."""
    data = json.loads((out / CV_RESULTS).read_text())
    if "summary" not in data:
        raise SystemExit(f"the cross-validation in {out} is not finished")
    check_split(dataset_path)
    if "init" in data and not (Path(data["init"]) / "final_model.pt").exists():
        raise SystemExit(f"first run --final for {data['init']}, this experiment continues from its final model")
    train_on_all(dataset_path, out, data, data["summary"]["median_best_epoch"], device)


def training_without_cv(dataset_path: Path, out: Path, config: TrainingConfig, device: torch.device,
                        init: Path | None = None) -> None:
    """All images for config.epochs epochs, continuing from the final model of `init`. Nothing is validated, so the
    experiment has no folds and no row in experiments.csv."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already contains an experiment, choose a new --out (or delete the folder yourself)")
    check_split(dataset_path)
    data = {"run": run_info(), "dataset": str(dataset_path), "config": vars(config), "folds": []}
    if init is not None:
        check_init(init, [], config)
        if not (init / "final_model.pt").exists():
            raise SystemExit(f"{init} has no final_model.pt, train it with --final or --no-cv first")
        data["init"] = str(init)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / CV_RESULTS, data)
    train_on_all(dataset_path, out, data, config.epochs, device)


def train_on_all(dataset_path: Path, out: Path, data: dict, epochs: int, device: torch.device) -> None:
    """Trains on all images and saves final_model.pt; `data` = content of cv_results.json in `out`."""
    config = load_config(out)
    print(f"final training on all images, {epochs} epochs")

    set_seed()
    dataset = SampleDataset(dataset_path, config.image_size, train_transform(config))
    loader = make_loader(dataset, config, shuffle=True)
    net, optimizer, loss = build_model(config, device)
    if "init" in data:  # continues from the final model of the first experiment
        net.load_state_dict(torch.load(Path(data["init"]) / "final_model.pt", map_location=device))
    for epoch in range(epochs):
        net.freeze_encoder(epoch < config.freeze_epochs)
        train_loss = train(net, loader, loss, optimizer, device, config.accumulation_steps)
        print(f"Epoch {epoch}, train loss: {train_loss:.5f}")
    torch.save(net.state_dict(), out / "final_model.pt")
    save_json(out / CV_RESULTS, data | {"final": run_info() | {"epochs": epochs, "images": dataset.image_ids}})
    print(f"saved {out / 'final_model.pt'}")


if __name__ == "__main__":
    parser = ArgumentParser(description="5-fold cross-validation and final training.")
    parser.add_argument("dataset_path", type=Path, help="RAVIR folder with training_images/ and training_masks/")
    parser.add_argument("--out", type=Path, required=True, help="folder of this experiment, e.g. cv_runs/r34")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                        help="change TrainingConfig for this experiment only, e.g. encoder=resnet50 epochs=300")
    parser.add_argument("--init", type=Path, help="experiment whose fold models are trained further, e.g. cv_runs/r34")
    parser.add_argument("--folds", type=int, default=5, choices=range(1, 6), help="run only the first folds")
    parser.add_argument("--final", action="store_true",
                        help="after the cross-validation: train on all images with the config it was run with")
    parser.add_argument("--no-cv", action="store_true",
                        help="train on all images right away, the number of epochs is given by --set epochs=...")
    args = parser.parse_args()
    if args.final and (args.set or args.init or args.folds != 5):
        parser.error("--final uses the settings of the cross-validation, --set, --init and --folds have no effect")
    if args.no_cv and (args.final or args.folds != 5):
        parser.error("--no-cv cannot be combined with --final and --folds")
    if args.no_cv and not any(change.startswith("epochs=") for change in args.set):
        parser.error("--no-cv needs --set epochs=..., there is no validation to stop the training")

    device = get_device()
    print(f"Computing with {device}!")
    if args.final:
        final_training(args.dataset_path, args.out, device)
    else:
        config = config_with(args.set)
        print(f"Config: {vars(config)}")
        if args.no_cv:
            training_without_cv(args.dataset_path, args.out, config, device, args.init)
        else:
            cross_validation(args.dataset_path, args.out, config, device, args.init, args.folds)
