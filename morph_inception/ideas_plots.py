# Description:
# Draws what ideas.py saved in results/ideas/:
#   results/ideas.png  error of every variant, one dot per seed
#   results/both.png   pictures with both kinds of noise going through the network which chooses for every pixel
#   results/ideas.md   the same numbers in tables, below the line MARK. The text above it is written by hand and stays.
#
# Usage:
#   python ideas_plots.py [--both pixel] [--seed 0]

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from ideas import CLEAN, RESULTS, VARIANTS, PLAIN
from plots import COLORS, INK, MUTED, show

MARK = "<!-- tables made by ideas_plots.py, do not edit below -->"
UNCHANGED = {"mixed": 0.1476, "both": 0.1462}  # error of the picture without a change
TITLES = {"mixed": "white or black noise in the picture", "both": "white and black noise in the same picture"}


def load(task: str) -> dict[str, list[dict]]:
    runs = {v: [torch.load(f) for f in sorted(RESULTS.glob(f"{task}_{v}_[0-9].pt"))] for v in [*PLAIN, *VARIANTS]}
    return {variant: r for variant, r in runs.items() if r}


def clean(run: dict) -> bool:
    return max(run["sides"]) < CLEAN


def errors(results: dict[str, dict], path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for ax, (task, runs) in zip(axes, results.items()):
        for row, (variant, seeds) in enumerate(runs.items()):
            values = [run["error"] for run in seeds]
            color = COLORS["dilation"] if variant in PLAIN else COLORS["erosion"]
            ax.scatter(values, [row] * len(values), s=42, color=color, alpha=0.65, linewidths=0, zorder=3)
            ax.plot([np.mean(values)] * 2, [row - 0.3, row + 0.3], color=INK, linewidth=2, zorder=4)
        reference = np.mean([run["error"] for run in runs["softmax"]])
        ax.axvline(reference, color=MUTED, linestyle=":", linewidth=1.2)
        ax.text(reference, -0.75, " softmax", color=MUTED, fontsize=8, va="center")
        ax.axvline(CLEAN, color=COLORS["convolution"], linewidth=1.2)
        ax.text(CLEAN, -0.75, " clean", color=MUTED, fontsize=8, va="center")
        ax.set_yticks(range(len(runs)), [name.replace("_", " + ") if name not in PLAIN else name.replace("_", " ")
                                         for name in runs], fontsize=9)
        ax.set_ylim(len(runs) - 0.5, -1.1), ax.set_xlim(left=0)
        ax.set_title(TITLES[task], fontsize=11, color=INK)
        ax.set_xlabel(f"error on new pictures (RMSE), without a change {UNCHANGED[task]:.3f}", fontsize=9)
        ax.grid(axis="x", alpha=0.2), ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("One dot = one random start, black line = their average", fontsize=10, color=INK)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def pictures(run: dict, plain: dict, path) -> None:
    """Every row is one picture. The color in the maps is the mixture of the branch colors by their weights."""
    data, colors = run["pictures"], torch.tensor([matplotlib_rgb(c) for c in COLORS.values()], dtype=torch.float32)
    figure, axes = plt.subplots(3, 7, figsize=(14, 6.7), layout="constrained")
    for i, row in enumerate(axes):
        maps = [torch.einsum("bhw,bc->hwc", data["maps"][i, layer], colors).clamp(0, 1) for layer in range(2)]
        answer = np.ma.masked_invalid(data["answer"][i, 0].numpy())
        for ax, image, title in ((row[0], data["input"][i, 0], "input"), (row[1], maps[0], "choice in layer 1"),
                                 (row[2], data["middle"][i, 0], "after layer 1"), (row[3], maps[1], "choice in layer 2"),
                                 (row[4], data["output"][i, 0], "output"), (row[5], answer, "right answer"),
                                 (row[6], plain["pictures"]["output"][i, 0], "plain CNN, same size")):
            show(ax, image, title if i == 0 else "")
        row[5].set_facecolor("#e8c547")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()] + [plt.Rectangle((0, 0), 1, 1, color="#e8c547")]
    figure.legend(handles, [*COLORS, "not evaluated"], loc="outside lower center", ncols=4, frameon=False, fontsize=10)
    figure.suptitle(f"White noise on one side, black on the other. {run['variant'].replace('_', ' + ')}: error "
                    f"{run['error']:.3f}, plain CNN {plain['error']:.3f}", fontsize=12, color=INK)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def matplotlib_rgb(color: str) -> tuple:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def table(results: dict[str, dict], path) -> None:
    lines = [MARK, "", "Error (RMSE) on 64 new pictures, average of the seeds. Weights are erosion / dilation / "
             "convolution. *Constant* = error when the choice is replaced by its average weights. "
             f"*Clean* = seeds with an error below {CLEAN} for both kinds of noise.", ""]
    for task, runs in results.items():
        lines += [f"## {task}: {TITLES[task]}", "",
                  "| variant | parameters | error | seeds 0 to 4 | white | black | constant | clean |",
                  "|---|---|---|---|---|---|---|---|"]
        for variant, seeds in runs.items():
            e = [run["error"] for run in seeds]
            white, black = np.mean([run["sides"] for run in seeds], axis=0)
            constant = f"{np.mean([run['constant'] for run in seeds]):.3f}" if "constant" in seeds[0] else "-"
            every = ", ".join(f"{v:.3f}" for v in e)
            lines.append(f"| {variant} | {seeds[0]['parameters']} | {np.mean(e):.3f} | {every} | "
                         f"{white:.3f} | {black:.3f} | {constant} | {sum(map(clean, seeds))} of {len(seeds)} |")
        lines += ["", f"Picture without a change: {UNCHANGED[task]:.3f}.", "",
                  "| variant, seed | white: layer 1 | layer 2 | black: layer 1 | layer 2 |", "|---|---|---|---|---|"]
        for variant, seeds in runs.items():
            for run in seeds if variant in VARIANTS else []:
                cells = [" / ".join(f"{v:.2f}" for v in w) for w in run["weights"].reshape(4, 3).tolist()]
                lines.append(f"| {variant}, {run['seed']} | " + " | ".join(cells) + " |")
        lines.append("")
    text = path.read_text().split(MARK)[0] if path.exists() else ""
    path.write_text(text + "\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--both", default="smooth_pixel", choices=VARIANTS, help="variant in both.png")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    results = {task: load(task) for task in ("mixed", "both")}
    errors(results, RESULTS.parent / "ideas.png")
    table(results, RESULTS.parent / "ideas.md")
    plain = "plain_wide" if "pixel" in args.both else "plain"
    pictures(results["both"][args.both][args.seed], results["both"][plain][args.seed], RESULTS.parent / "both.png")
