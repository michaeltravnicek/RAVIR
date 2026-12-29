# Description:
# Draws what train.py saved in results/:
#   <task>.png   the picture through both layers, the learned elements and the weights of the branches
#   learning.gif the same three networks while they learn
#   errors.png   error of the network and of the plain CNN during the training
#   mixed.png    task mixed: a picture with white and a picture with black noise going through the same network
#   mixed.gif    the same while it learns (mixed_normalized.* is the network trained with --se normalized)
#
# Usage:
#   python plots.py [--seed 0]

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from data import NOISES
from network import BRANCHES

RESULTS = Path(__file__).parent / "results"
TITLES = {"opening": "Opening", "closing": "Closing", "cnn": "Two-layer CNN"}
COLORS = {"erosion": "#2a78d6", "dilation": "#eb6834", "convolution": "#1baf7a"}
INK, MUTED = "#0b0b0b", "#6b6a65"


def show(ax, image, title="", **options):
    ax.clear()
    ax.imshow(image, **{"cmap": "gray", "vmin": 0, "vmax": 1, **options})
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([]), ax.set_yticks([])


def bars(ax, weights, title):
    """Weights 0..1 which Squeeze and Excitation gave to the branches."""
    ax.clear()
    ax.barh(range(3), weights, color=[COLORS[b] for b in BRANCHES], height=0.6)
    for i, value in enumerate(weights):
        ax.text(value + 0.03, i, f"{value:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.25), ax.set_ylim(2.6, -0.6)
    ax.set_yticks(range(3), BRANCHES, fontsize=9), ax.set_xticks([])
    ax.set_title(title, fontsize=9, color=INK)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)


def element(ax, values, branch, weight):
    """Element (white = belongs to it, black = does not) or kernel of the convolution. Unused branches are faded."""
    if branch == "convolution":
        limit = max(abs(values).max(), 1e-6)
        show(ax, values, branch, cmap="RdBu_r", vmin=-limit, vmax=limit)
    else:
        show(ax, values - values.max(), branch, vmin=-0.8, vmax=0)
    ax.images[0].set_alpha(1.0 if weight > 0.1 else 0.15)
    for spine in ax.spines.values():
        spine.set_color(COLORS[branch]), spine.set_linewidth(2)


def summary(data, path):
    last = data["history"][-1]
    figure = plt.figure(figsize=(12, 6.6), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=[1.15, 1])
    span = {"vmin": 0, "vmax": max(1.0, data["target"].max().item())}
    if data["task"] == "cnn":
        span["vmax"] = data["target"].max().item()
    images = [("input", data["input"], {}), ("after layer 1", last["middle"], {"vmin": None, "vmax": None}
              if data["task"] == "cnn" else {}), ("after layer 2 = output", last["output"], span),
              ("right answer", data["target"], span), ("plain CNN of the same size", data["plain_output"], span)]
    for ax, (title, image, options) in zip(top.subplots(1, 5), images):
        show(ax, image, title, **options)
    top.suptitle(f"{TITLES[data['task']]}: error {data['curve'][-1][1]:.4f}, "
                 f"plain CNN {data['plain_curve'][-1][1]:.4f}", fontsize=13, color=INK)
    axes = bottom.subplots(1, 8, width_ratios=[1.7, 1, 1, 1] * 2)
    for layer in range(2):
        row = axes[layer * 4:layer * 4 + 4]
        bars(row[0], last["weights"][layer].numpy(), f"layer {layer + 1}: weights from SE")
        for i, branch in enumerate(BRANCHES):
            element(row[i + 1], last["elements"][layer, i].numpy(), branch, last["weights"][layer, i])
    figure.savefig(path, dpi=130)
    plt.close(figure)


def animation(runs, path):
    figure, axes = plt.subplots(len(runs), 6, figsize=(11, 2.1 * len(runs) + 0.4), layout="constrained",
                                width_ratios=[1, 1.35, 1, 1.35, 1, 1])
    frames = list(range(len(runs[0]["history"]))) + [len(runs[0]["history"]) - 1] * 12  # wait at the end

    def draw(frame):
        for row, data in zip(axes, runs):
            now, task = data["history"][frame], data["task"]
            top = data["target"].max().item() if task == "cnn" else 1
            show(row[0], data["input"], "input")
            row[0].set_ylabel(TITLES[task], fontsize=11, color=INK)
            bars(row[1], now["weights"][0].numpy(), "layer 1")
            show(row[2], now["middle"], "after layer 1", **({"vmin": None, "vmax": None} if task == "cnn" else {}))
            bars(row[3], now["weights"][1].numpy(), "layer 2")
            show(row[4], now["output"], f"output, error {data['curve'][frame][1]:.3f}", vmax=top)
            show(row[5], data["target"], "right answer", vmax=top)
        figure.suptitle(f"step {runs[0]['history'][frame]['step']}", fontsize=12, color=INK)

    FuncAnimation(figure, draw, frames=frames).save(path, writer=PillowWriter(fps=6), dpi=70)
    plt.close(figure)


def errors(runs, path):
    figure, axes = plt.subplots(1, len(runs), figsize=(12, 3.4), layout="constrained", sharey=True)
    for ax, data in zip(axes, runs):
        for key, name, color in (("curve", "erosion + dilation + convolution + SE", "#2a78d6"),
                                 ("plain_curve", "plain CNN of the same size", "#eb6834")):
            steps, values = np.array(data[key]).T
            ax.plot(steps + 1, values, color=color, linewidth=2, label=name)
        ax.axhline(data["unchanged"], color=MUTED, linewidth=1, linestyle=":", label="picture without a change")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_title(TITLES[data["task"]], fontsize=11, color=INK), ax.set_xlabel("training step")
        ax.grid(alpha=0.2), ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("error on new pictures (RMSE)"), axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    figure.savefig(path, dpi=130)
    plt.close(figure)


def draw_pair(axes, data, frame):
    """One row per picture: input, weights and image after layer 1, weights and image after layer 2, right answer.
    The weights are averages over all test pictures with this kind of noise."""
    now = data["history"][frame]
    for i, (row, noise, answer) in enumerate(zip(axes, NOISES, ("opening", "closing"))):
        show(row[0], data["input_pair"][i], "input")
        row[0].set_ylabel(f"{noise} noise", fontsize=11, color=INK)
        bars(row[1], now["weights_by_noise"][i, 0].numpy(), "layer 1: average SE weights")
        show(row[2], now["middle_pair"][i], "after layer 1")
        bars(row[3], now["weights_by_noise"][i, 1].numpy(), "layer 2: average SE weights")
        show(row[4], now["output_pair"][i], "after layer 2 = output")
        show(row[5], data["target_pair"][i], f"right answer ({answer})")


def pair_title(data):
    return "One network for both kinds of noise" + ("" if data["se"] == "original" else f", SE {data['se']}")


def pair_summary(data, path):
    last = data["history"][-1]
    figure = plt.figure(figsize=(14, 7.4), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=[2.5, 1])
    axes = top.subplots(2, 7, width_ratios=[1, 1.15, 1, 1.15, 1, 1, 1])
    draw_pair(axes, data, -1)
    for i in range(2):
        show(axes[i, 6], data["plain_pair"][i], "plain CNN")
    (white, black), (plain_white, plain_black) = data["errors_by_noise"]
    top.suptitle(f"{pair_title(data)}: error {white:.3f} white, {black:.3f} black (plain CNN {plain_white:.3f}, "
                 f"{plain_black:.3f}). With the same SE weights for all pictures {data['curve'][-1][1]:.3f} grows to "
                 f"{data['constant_weights'][0]:.3f}", fontsize=11, color=INK)
    for layer, part in enumerate(bottom.subfigures(1, 2)):
        part.suptitle(f"layer {layer + 1}: what the branches learned, common for both pictures", fontsize=9, color=INK)
        for i, (ax, branch) in enumerate(zip(part.subplots(1, 3), BRANCHES)):
            element(ax, last["elements"][layer, i].numpy(), branch, last["weights_by_noise"][:, layer, i].max())
    figure.savefig(path, dpi=120)
    plt.close(figure)


def pair_animation(data, path):
    figure, axes = plt.subplots(2, 6, figsize=(12, 4.6), layout="constrained", width_ratios=[1, 1.35, 1, 1.35, 1, 1])
    last = len(data["history"]) - 1

    def draw(frame):
        draw_pair(axes, data, frame)
        figure.suptitle(f"{pair_title(data)}, step {data['history'][frame]['step']}, error "
                        f"{data['curve'][frame][1]:.3f}", fontsize=12, color=INK)

    FuncAnimation(figure, draw, frames=[*range(last + 1), *[last] * 12]).save(path, writer=PillowWriter(fps=6), dpi=70)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    files = [args.results / f"{task}_{args.seed}.pt" for task in TITLES]
    runs = [torch.load(file) for file in files if file.exists()]
    if runs:
        for run in runs:
            summary(run, args.results / f"{run['task']}.png")
        errors(runs, args.results / "errors.png")
        animation(runs, args.results / "learning.gif")
    for name in ("mixed", "mixed_normalized"):
        file = args.results / f"{name}_{args.seed}.pt"
        if file.exists():
            data = torch.load(file)
            pair_summary(data, args.results / f"{name}.png")
            pair_animation(data, args.results / f"{name}.gif")
