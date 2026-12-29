# Colours and small helpers for the pictures of answers.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

ARTERY, VEIN, MISSED, FALSE, SWAPPED = map(to_rgb, ("#f07848", "#4a90e2", "#f5d547", "#8a8a8a", "#e23fc4"))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.facecolor": "white"})


def paint(answer):
    out = np.zeros((*answer.shape, 3))
    out[answer == 1], out[answer == 2] = ARTERY, VEIN
    return out


def errors(answer, m):
    out = paint(m) * 0.35
    out[(m > 0) & (answer == 0)], out[(m == 0) & (answer > 0)] = MISSED, FALSE
    out[(m > 0) & (answer > 0) & (answer != m)] = SWAPPED
    return out


def show(ax, picture, title, **how):
    h = ax.imshow(picture, **{"cmap": "gray", "interpolation": "nearest", **how})
    ax.set_title(title), ax.set_xticks([]), ax.set_yticks([])
    return h


def legend(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ARTERY, VEIN, MISSED, FALSE, SWAPPED)]
    fig.legend(handles, ["tepna", "žíla", "přehlédnutá céva", "céva navíc", "prohozená tepna a žíla"], loc="outside lower center", ncols=5, frameon=False)
