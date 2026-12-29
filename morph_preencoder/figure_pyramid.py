# Diagram of the variant +pyramid -> results/ravir_small_test/7_pyramida.png
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, BLUE, GRAY, ORANGE = "#1a1a19", "#5f5e58", "#cfe0f5", "#ebeae4", "#d9480f"
LEVELS = [("512×512", 16), ("256×256", 32), ("128×128", 64), ("64×64", 128), ("32×32", 128)]
fig, axes = plt.subplots(1, 1, figsize=(15, 6.8), layout="constrained", facecolor="white")


def box(ax, x, y, w, h, text, color, edge="#8a897f", bold=False, size=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, *points, color="#4b4a45", lw=1.6):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(a, b), color=color, lw=lw, solid_capstyle="round")
    ax.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=16))


for ax, new in ((axes, False),):
    ax.set(xlim=(0, 22.4), ylim=(-0.4, 10.9 if new else 9.1))
    ax.axis("off")
    ax.set_title("Mapy pre-encoderu ve všech patrech encoderu", fontsize=18, weight="bold", loc="left", color=INK, pad=8)
    top = 7.3
    box(ax, 0.1, top, 1.7, 1.2, "snímek\n1 kanál", GRAY)
    box(ax, 2.6, top - 0.35, 4.3, 1.9, "pre-encoder, 512×512\nkonvoluce 3×3\n4 morfologické bloky\n32 map", BLUE, bold=False)
    arrow(ax, (1.8, top + 0.6), (2.6, top + 0.6))
    box(ax, 7.7, top, 1.9, 1.2, "upravený\nsnímek\n1 kanál", GRAY, size=10.5)
    arrow(ax, (6.9, top + 0.6), (7.7, top + 0.6))
    ax.text(7.75, top + 1.42, "32 → 1", ha="left", fontsize=11.5, color=MUTED)
    xs, step = 10.4, 1.72
    down, up = [], []
    for i, (size, c) in enumerate(LEVELS):
        y, h = top - i * step, 1.2
        if i < 4:
            box(ax, xs + i * 0.55, y, 1.9, h, f"{c} map\n{size}", GRAY, size=11)
            box(ax, xs + 7.0 - i * 0.55, y, 1.9, h, f"{c} map\n{size}", GRAY, size=11)
            arrow(ax, (xs + i * 0.55 + 1.9, y + h / 2), (xs + 7.0 - i * 0.55, y + h / 2), color="#9a998f")
            down.append((xs + i * 0.55 + 0.95, y))
            up.append((xs + 7.0 - i * 0.55 + 0.95, y))
        else:
            box(ax, xs + 2.5, y, 3.9, h, f"{c} map\n{size}", GRAY, size=11)
            down.append((xs + 2.85, y)), up.append((xs + 6.05, y))
    for i in range(4):
        arrow(ax, (down[i][0] + 0.25, down[i][1]), (down[i][0] + 0.25, down[i + 1][1] + 1.2))
        arrow(ax, (up[i][0] - 0.25, up[i + 1][1] + 1.2), (up[i][0] - 0.25, up[i][1]))
    ax.text(xs + 4.45, top + 0.72, "spoj U-Netu", ha="center", fontsize=10.5, color=MUTED)
    ax.text(xs + 8.9, 0.72, "zvětšování", ha="center", fontsize=11.5, color=MUTED)
    ax.text(xs + 4.45, -0.22, "malý U-Net", ha="center", fontsize=13, color=INK, weight="bold")
    arrow(ax, (9.6, top + 0.6), (xs, top + 0.6))
    box(ax, 20.1, top - 0.1, 2.1, 1.4, "výstup 1×1\npozadí, tepna,\nžíla", GRAY, size=10.5)
    arrow(ax, (xs + 8.9, top + 0.6), (20.1, top + 0.6))
    for i in range(1, 5):  # the maps of the pre-encoder reduced for every smaller level
        y, x = top - i * step + 0.6, xs + (i * 0.55 if i < 4 else 2.5)
        arrow(ax, (4.75, top - 0.35), (4.75, y), (6.0, y), color=ORANGE, lw=2.4)
        box(ax, 6.0, y - 0.42, 3.3, 0.84, f"zmenšit na 1/{2 ** i}\nmax, min, průměr", "#fbe3d6", edge=ORANGE, size=10.5)
        arrow(ax, (9.3, y), (x, y), color=ORANGE, lw=2.4)
        ax.text(9.65, y + 0.14, "+", fontsize=17, color=ORANGE, weight="bold", ha="center")
    ax.text(2.35, 3.2, "32 map pre-encoderu\njde do každého\npatra encoderu", ha="center", va="center", fontsize=12.5, color=ORANGE, weight="bold")
fig.savefig(Path(__file__).parent / "results/ravir_small_test/7_pyramida.png", dpi=85)
