# Diagram of the small U-Net with the pre-encoder, now and with the shortcut in the full resolution -> results/ravir_small_test/5_architektura.png
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, BLUE, GRAY, ORANGE = "#1a1a19", "#5f5e58", "#cfe0f5", "#ebeae4", "#d9480f"
LEVELS = [("512×512", 16), ("256×256", 32), ("128×128", 64), ("64×64", 128), ("32×32", 128)]
fig, axes = plt.subplots(2, 1, figsize=(15, 14.3), height_ratios=[9.5, 11.3], layout="constrained", facecolor="white")


def box(ax, x, y, w, h, text, color, edge="#8a897f", bold=False, size=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, *points, color="#4b4a45", lw=1.6):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(a, b), color=color, lw=lw, solid_capstyle="round")
    ax.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=16))


for ax, new in zip(axes, (False, True)):
    ax.set(xlim=(0, 22.4), ylim=(-0.4, 10.9 if new else 9.1))
    ax.axis("off")
    ax.set_title("Se zkratkou v plném rozlišení (návrh)" if new else "Teď", fontsize=18, weight="bold", loc="left", color=INK, pad=8)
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
    ax.text(xs + 0.1, 0.72, "zmenšování", ha="center", fontsize=11.5, color=MUTED)
    ax.text(xs + 8.9, 0.72, "zvětšování", ha="center", fontsize=11.5, color=MUTED)
    ax.text(xs + 4.45, -0.22, "malý U-Net", ha="center", fontsize=13, color=INK, weight="bold")
    arrow(ax, (9.6, top + 0.6), (xs, top + 0.6))
    box(ax, 20.1, top - 0.1, 2.1, 1.4, "výstup 1×1\npozadí, tepna,\nžíla", GRAY, size=10.5)
    arrow(ax, (xs + 8.9, top + 0.6), (20.1, top + 0.6))
    if new:
        arrow(ax, (4.75, top + 1.55), (4.75, 10.0), (21.15, 10.0), (21.15, top + 1.3), color=ORANGE, lw=3.2)
        ax.text(12.9, 10.2, "zkratka: všech 32 map v plném rozlišení rovnou k výstupu", ha="center", fontsize=13.5, color=ORANGE, weight="bold")
        ax.text(12.9, 9.62, "poslední vrstva pak vidí 16 + 32 map místo 16, přibude 96 parametrů", ha="center", va="center", fontsize=11.5, color=MUTED)
    else:
        ax.text(7.3, 5.9, "tady se 32 map\nzúží na jediný kanál", ha="center", va="center", fontsize=12, color=ORANGE, weight="bold")
        arrow(ax, (7.3, 6.35), (7.3, top + 0.45), color=ORANGE, lw=2.2)
fig.savefig(Path(__file__).parent / "results/ravir_small_test/5_architektura.png", dpi=85)
