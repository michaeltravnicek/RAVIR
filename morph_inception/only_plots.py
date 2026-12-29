# Description:
# Network with only erosion and dilation, one for white and black noise: results/only.png shows what it does with a picture
# with white and with black noise and which elements it learned, first with the original SE, then with the best choice.
#
# Usage:
#   python only_plots.py

import matplotlib.pyplot as plt
import numpy as np
import torch

from data import ELEMENT
from ideas import RESULTS
from plots import INK, MUTED, show

VARIANTS = {"only_original": "původní SE", "only_smooth_statistics": "SE vidí i maximum a minimum + hladká morfologie"}


def median_run(variant: str) -> dict:
    return sorted((torch.load(f) for f in RESULTS.glob(f"mixed_{variant}_[0-9].pt")), key=lambda run: run["error"])[2]


def text(weights) -> str:
    return "\n".join(f"{name} {w:.2f}" for name, w in zip(("eroze", "dilatace"), weights))


if __name__ == "__main__":
    figure = plt.figure(figsize=(13, 13), layout="constrained")
    for part, (variant, title) in zip(figure.subfigures(2, 1), VARIANTS.items()):
        run = median_run(variant)
        part.suptitle(f"{title}: chyba {run['error']:.3f} (prostřední z pěti startů)".replace(".", ","), fontsize=13, color=INK)
        axes = part.subplots(3, 4)
        p = run["pictures"]
        for i, noise in enumerate(("bílý šum", "černý šum")):
            for ax, key, name in zip(axes[i], ("input", "middle", "output", "answer"),
                                     ("vstup", "po vrstvě 1", "výstup", "správně")):
                show(ax, p[key][i, 0], f"{noise}: {name}")
            for layer in range(2):
                axes[i, layer + 1].set_xlabel(text(run["weights"][i, layer]).replace(".", ",").replace("\n", ", "), fontsize=10)
        for ax, key in zip(axes[2], ("first.erosion", "first.dilation", "second.erosion", "second.dilation")):
            w = run["network"][key].cpu().numpy()
            w = w - w.max()
            ax.imshow(w, cmap="viridis", vmin=-0.4, vmax=0)
            ax.contour(np.kron(ELEMENT, np.ones((20, 20))), levels=[0.5], colors="white", linewidths=1.5, extent=(-0.5, 4.5, -0.5, 4.5))
            layer, name = key.split(".")
            ax.set_title(f"element: vrstva {1 if layer == 'first' else 2}, " + {"erosion": "eroze", "dilation": "dilatace"}[name],
                         fontsize=10, color=INK)
            ax.set_xticks([]), ax.set_yticks([])
    figure.supxlabel("Elementy: žlutá = pixel do elementu patří, tmavá = nepatří. Bílá čára = správný kosočtverec.", fontsize=10, color=MUTED)
    figure.savefig(RESULTS.parent / "only.png", dpi=110)
