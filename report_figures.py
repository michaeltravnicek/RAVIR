# Pictures for report.ipynb which need the augmentations or the trained networks -> report_figures/*.png
# Usage: python report_figures.py      (run it again after every finished experiment, then run the notebook)

import copy
import json
import random
from pathlib import Path

import albumentations as A
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import training
from dataset import load_image, mask_to_classes, vessel_channels
from evaluation import mean_dice, predict
from results import CLASS_COLORS, CV_RESULTS, ERROR_COLORS, TEST_RESULTS

DATA, RUNS, FIGURES = Path("RAVIR Dataset/train_cv"), Path("cv_runs"), Path("report_figures")
TEST_DATA = Path("RAVIR Dataset/own_test")
BASELINE = "1_baseline"
IMPROVED = {  # experiments with 5 folds, the best of them is compared with the baseline; labels as in report.ipynb
    "2_augment": "+ augmentation",
    "3_augment_loss": "+ Dice and clDice loss",
    "4_channels": "+ CLAHE and top-hat channels",
}


def load(name: str) -> dict:
    """Results of a finished experiment, {} if it does not exist or not all 5 folds are finished."""
    path = RUNS / name / CV_RESULTS
    data = json.loads(path.read_text()) if path.exists() else {}
    return data if "summary" in data else {}


def load_mask(image_id: str, size: int = 768, data: Path = DATA) -> np.ndarray:
    mask = Image.open(data / "training_masks" / f"{image_id}.png").convert("L")
    return mask_to_classes(np.array(mask.resize((size, size), Image.Resampling.NEAREST)))


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=80)
    print("saved", FIGURES / f"{name}.png")


def augmentation(image: np.ndarray, mask: np.ndarray) -> None:
    grid = image.copy()  # the grid only shows how the pixels moved
    for k in range(0, 512, 64):
        grid[k:k + 2], grid[:, k:k + 2] = (255, 220, 0), (255, 220, 0)

    def augment(transforms, picture, seed):
        chain = A.Compose(transforms)
        chain.set_random_state(np.random.default_rng(seed), random.Random(seed))
        out = chain(image=picture, mask=mask)
        return out["image"], out["mask"]

    panels = []
    for t in copy.deepcopy(training.AUGMENT):  # each one alone, always switched on
        title, t.p = f"{type(t).__name__} ({t.p:.0%} of images)", 1.0
        panels.append((title, augment([t], grid if isinstance(t, A.DualTransform) else image, 1)[0]))
    panels += [("", None)] * (-len(panels) % 4)
    for seed in range(4):  # all together, as in training, with the vessels of the mask
        picture, m = augment(copy.deepcopy(training.AUGMENT), image, seed)
        overlay = np.where(m[..., None] > 0, 0.4 * picture + 0.6 * CLASS_COLORS[m], picture).astype(np.uint8)
        panels.append((f"all together, example {seed + 1}", overlay))
    fig, axes = plt.subplots(len(panels) // 4, 4, figsize=(15, len(panels)), layout="constrained")
    for ax, (title, picture) in zip(axes.flat, panels):
        ax.axis("off")
        if picture is not None:
            ax.imshow(picture), ax.set_title(title, fontsize=11)
    save(fig, "augmentation")


def channels(image: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for k, (ax, title) in enumerate(zip(axes, ("original", "CLAHE", "black top-hat"))):
        ax.imshow(vessel_channels(image)[..., k], cmap="gray"), ax.set_title(title), ax.axis("off")
    save(fig, "channels")


def prediction(name: str, image_id: str, data: Path = DATA) -> np.ndarray:
    """Plain prediction by a model which has not seen this image: the fold model, or the final one for the test images."""
    model = "final_model" if data == TEST_DATA else \
        f"fold{next(f['fold'] for f in load(name)['folds'] if image_id in f['images'])}"
    config, device = training.load_config(RUNS / name), training.get_device()
    net = training.make_network(config, pretrained=False).to(device)
    net.load_state_dict(torch.load(RUNS / name / f"{model}.pt", map_location=device))
    x = training.val_transform(config)(image=load_image(data / "training_images" / f"{image_id}.png", config.image_size))["image"]
    with torch.no_grad():
        return predict(net, x[None].to(device), (768, 768))[0].argmax(axis=0)


def error_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    found = (gt > 0) & (pred > 0)
    kinds = {"correct": found & (pred == gt), "artery/vein swapped": found & (pred != gt),
             "missed": (gt > 0) & (pred == 0), "extra": (gt == 0) & (pred > 0)}
    picture = np.zeros((*gt.shape, 3), np.uint8)
    for kind, where in kinds.items():
        picture[where] = ERROR_COLORS[kind]
    return picture


def errors() -> None:
    """The baseline and the best model on the baseline's worst, typical and best image."""
    finished = [name for name in IMPROVED if load(name)]
    if not load(BASELINE) or not finished:
        return print("errors: the baseline or an improved experiment is not finished yet")
    best = max(finished, key=lambda name: load(name)["summary"]["dice"]["mean"])
    order = sorted((m["dice"], i) for f in load(BASELINE)["folds"] for i, m in f["images"].items())
    fig, axes = plt.subplots(3, 4, figsize=(15, 12), layout="constrained")
    for row, (_, i) in zip(axes, (order[0], order[len(order) // 2], order[-1])):
        gt = load_mask(i)
        row[0].imshow(Image.open(DATA / "training_images" / f"{i}.png"), cmap="gray"), row[0].set_title(i)
        row[1].imshow(CLASS_COLORS[gt]), row[1].set_title("mask: artery red, vein blue")
        for ax, name, label in ((row[2], BASELINE, "baseline"), (row[3], best, IMPROVED[best])):
            pred = prediction(name, i)
            ax.imshow(error_map(pred, gt)), ax.set_title(f"{label}: Dice {mean_dice(pred, gt):.3f}")
    error_legend(fig, axes)
    save(fig, "errors")


def error_legend(fig, axes) -> None:
    for ax in axes.flat:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(color) / 255, label=kind) for kind, color in ERROR_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, title="colours of the error maps")


def final_test() -> None:
    """Final model on the images put aside, only after inference.py has evaluated them."""
    for name in (n for n in IMPROVED if (RUNS / n / TEST_RESULTS).exists()):
        images = json.loads((RUNS / name / TEST_RESULTS).read_text())["images"]
        fig, axes = plt.subplots(len(images), 4, figsize=(15, 4 * len(images)), layout="constrained", squeeze=False)
        for row, (i, metrics) in zip(axes, images.items()):
            gt, pred = load_mask(i, data=TEST_DATA), prediction(name, i, TEST_DATA)
            assert abs(mean_dice(pred, gt) - metrics["dice"]) < 1e-3, f"{i}: different result than inference.py"
            row[0].imshow(Image.open(TEST_DATA / "training_images" / f"{i}.png"), cmap="gray"), row[0].set_title(i)
            row[1].imshow(CLASS_COLORS[gt]), row[1].set_title("mask: artery red, vein blue")
            row[2].imshow(CLASS_COLORS[pred]), row[2].set_title("prediction")
            row[3].imshow(error_map(pred, gt)), row[3].set_title(f"errors: Dice {metrics['dice']:.3f}")
        error_legend(fig, axes)
        save(fig, "test")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    sample = min(p.stem for p in (DATA / "training_images").glob("*.png"))
    picture = load_image(DATA / "training_images" / f"{sample}.png", 512)
    augmentation(picture, load_mask(sample, 512))
    channels(load_image(DATA / "training_images" / "IR_Case_051.png", 512))  # uneven illumination, clear effect of top-hat
    errors()
    final_test()
