# Description:
# Shows how the diffusion from vessel_diffusion.py moves the heat (= probability of a vessel).
# Usage: python algo/vessel_diffusion_preview.py    (needs the models of cv_runs/3_augment_loss)
# Saves next to this file:
#   diffusion_principle.png   made-up vessel with a gap: the same blur in all directions vs. along the vessel only
#   diffusion_heat.png        real prediction: heat in time, what was added and removed, final classes
#   diffusion_directions.png  directions and conductivity in every place, and where the heat flows
#   diffusion.gif             the heat in time

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image

from algo.vessel_diffusion import diffuse, diffusion_tensor, gradient
from dataset import load_image, mask_to_classes
from evaluation import predict
from results import CLASS_COLORS, CV_RESULTS
from training import load_config, make_network, val_transform

HERE, RUN, DATA = ROOT / "algo", ROOT / "cv_runs/3_augment_loss", ROOT / "RAVIR Dataset/train_cv"
INK, MUTED, BLUE, ORANGE = "#0b0b0b", "#6b6a66", "#2a78d6", "#eb6834"
HEAT = dict(cmap="inferno", vmin=0, vmax=1)
# (title, image, centre y and x of the cut-out): one place where it helps and one where it harms
PLACES = [("weak places get filled", "IR_Case_035", 378, 179),
          ("a thin vessel cools down", "IR_Case_052", 291, 719)]
HALF = 48  # half of the size of the cut-out
PURE, SOURCE = dict(rho=4.0), dict(rho=2.0, source=True)  # pure diffusion and the variant with a heat source
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c9c8c2"})


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=110)
    plt.close(fig)
    print("saved", HERE / f"{name}.png")


def heat_of(prob: torch.Tensor) -> np.ndarray:
    return (1 - prob[0, 0]).cpu().numpy()


def principle(time: float = 80) -> None:
    angle, size = math.radians(25), 61
    y, x = torch.meshgrid(torch.arange(size) - size // 2, torch.arange(size) - size // 2, indexing="ij")
    along, across = x * math.cos(angle) + y * math.sin(angle), -x * math.sin(angle) + y * math.cos(angle)
    vessel = torch.exp(-across**2 / (2 * 1.5**2)) * torch.where(along.abs() < 4, 0.25, 0.9)
    start = torch.stack([1 - vessel, vessel, 0 * vessel])[None]
    states = [("start", start, MUTED), ("same in all directions", diffuse(start, time=time, across=1.0), ORANGE),
              ("along the vessel only", diffuse(start, time=time), BLUE)]

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.7), width_ratios=[1, 1, 1, 1.35, 1.35], layout="constrained")
    for ax, (title, prob, _) in zip(axes, states):
        picture = ax.imshow(heat_of(prob), **HEAT)
        ax.set(title=title, xticks=[], yticks=[])
    fig.colorbar(picture, ax=axes[2], label="probability of a vessel", shrink=0.9)
    s = np.linspace(-25, 25, 201)
    for ax, title, dx, dy, limit in ((axes[3], "profile along the vessel", math.cos(angle), math.sin(angle), 25),
                                     (axes[4], "profile across the vessel", -math.sin(angle), math.cos(angle), 8)):
        # the cut across the vessel is 15 px from the gap
        ox, oy = (0, 0) if limit == 25 else (15 * math.cos(angle), 15 * math.sin(angle))
        for name, prob, color in states:
            grid = torch.tensor(np.stack([(ox + s * dx), (oy + s * dy)], -1) / (size // 2), dtype=torch.float32)
            values = torch.nn.functional.grid_sample(1 - prob[:, :1].float(), grid[None, None], mode="bicubic",
                                                     align_corners=True)
            ax.plot(s, values[0, 0, 0], color=color, lw=2, label=name)
        ax.axhline(0.5, color=MUTED, lw=1, ls=":")
        ax.text(-limit, 0.51, "threshold", color=MUTED, fontsize=8, va="bottom")
        ax.set(title=title, xlabel="pixels", xlim=(-limit, limit), ylim=(0, 1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[3].legend(frameon=False, fontsize=7, handlelength=1.2, loc="center left", bbox_to_anchor=(0, 0.32))
    fig.suptitle(f"Made-up vessel with a gap, after time {time:g}")
    save(fig, "diffusion_principle")


def prediction(image_id: str, device: torch.device) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Probabilities by the model which has not seen this image in the training, ground truth and the gray image."""
    folds = json.loads((RUN / CV_RESULTS).read_text())["folds"]
    fold = next(f["fold"] for f in folds if image_id in f["images"])
    config = load_config(RUN)
    net = make_network(config, pretrained=False).to(device)
    net.load_state_dict(torch.load(RUN / f"fold{fold}.pt", map_location=device))
    path = DATA / "training_images" / f"{image_id}.png"
    gt = mask_to_classes(np.array(Image.open(DATA / "training_masks" / f"{image_id}.png")))
    x = val_transform(config)(image=load_image(path, config.image_size))["image"][None].to(device)
    return torch.tensor(predict(net, x, gt.shape)[0], device=device)[None], gt, np.array(Image.open(path).convert("L"))


def heat_figure(places: list) -> None:
    times = (0, 5, 20, 60)
    fig, axes = plt.subplots(4, 7, figsize=(17, 11), layout="constrained")
    row = 0
    for title, prob, gt, gray, cut in places:
        for name, options in (("pure diffusion", PURE), ("with a heat source", SOURCE)):
            states = [prob if t == 0 else diffuse(prob, time=t, **options) for t in times]
            ax = axes[row]
            for a, t, state in zip(ax, times, states):
                heat = a.imshow(heat_of(state)[cut], **HEAT)
                a.contour(heat_of(state)[cut], [0.5], colors="white", linewidths=0.8)
                a.set_title(f"heat, time {t}")
            change = ax[4].imshow((heat_of(states[2]) - heat_of(prob))[cut], cmap="RdBu_r", vmin=-0.4, vmax=0.4)
            ax[4].set_title("change at time 20")
            ax[5].imshow(CLASS_COLORS[states[2].argmax(1)[0].cpu().numpy()][cut])
            ax[5].set_title("classes at time 20")
            ax[6].imshow(CLASS_COLORS[gt][cut])
            ax[6].set_title("ground truth")
            ax[0].set_ylabel(f"{title}\n{name}", fontsize=10, labelpad=6)
            row += 1
    for a in axes.flat:
        a.set(xticks=[], yticks=[])
    fig.colorbar(heat, ax=axes[:2, 6], label="heat = probability of a vessel")
    fig.colorbar(change, ax=axes[2:, 6], label="change: red = warmer, blue = cooler")
    fig.suptitle("Heat on real predictions. White line = threshold 0.5; red = artery, blue = vein in the classes")
    save(fig, "diffusion_heat")


def directions_figure(place: tuple) -> None:
    _, prob, _, gray, cut = place
    vessel = 1 - prob[:, :1]
    a, b, c = diffusion_tensor(vessel, 1.0, SOURCE["rho"], 0.001)
    ux, uy = gradient(vessel)
    flow_x, flow_y = -(a * ux + b * uy), -(b * ux + c * uy)  # from warm to cold, along the vessel only
    a, b, c, flow_x, flow_y, ux, uy = (v[0, 0].cpu().numpy()[cut] for v in (a, b, c, flow_x, flow_y, ux, uy))
    conductivity = a + c - 0.001
    theta = 0.5 * np.arctan2(2 * b, a - c)  # direction of the vessel
    heat, step = heat_of(prob)[cut], 3
    y, x = np.mgrid[step // 2:heat.shape[0]:step, step // 2:heat.shape[1]:step]
    warm = heat[y, x] > 0.1

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.7), layout="constrained")
    axes[0].imshow(gray[cut], cmap="gray")
    axes[0].set_title("image")
    picture = axes[1].imshow(np.where(heat > 0.1, conductivity, np.nan), cmap="Blues", vmin=0, vmax=1)
    axes[1].quiver(x[warm], y[warm], np.cos(theta[y, x][warm]), np.sin(theta[y, x][warm]), angles="xy", pivot="mid",
                   headwidth=0, headlength=0, headaxislength=0, scale=26, width=0.005, color=ORANGE)
    axes[1].set_title("direction of the vessel and conductivity along it")
    fig.colorbar(picture, ax=axes[1], shrink=0.85)
    for ax, fx, fy, scale, title in (
            (axes[2], -ux, -uy, 3.0, "ordinary diffusion: heat escapes across the edges"),
            (axes[3], flow_x, flow_y, 0.6, "our diffusion: heat flows along (arrows 5x longer)")):
        picture = ax.imshow(heat, **HEAT)
        ax.quiver(x[warm], y[warm], fx[y, x][warm], fy[y, x][warm], angles="xy", scale=scale, width=0.005,
                  color="#7fd4ff")
        ax.set_title(title)
    fig.colorbar(picture, ax=axes[3], shrink=0.85, label="heat = probability of a vessel")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
    save(fig, "diffusion_directions")


def animation(places: list, frames: int = 41, step: float = 2.0) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), layout="constrained")
    states = [prob for _, prob, *_ in places]
    pictures, contours = [], [None, None]
    for ax, (title, prob, _, _, cut) in zip(axes, places):
        pictures.append(ax.imshow(heat_of(prob)[cut], **HEAT))
        ax.set(title=title, xticks=[], yticks=[])
    fig.colorbar(pictures[1], ax=axes, label="heat = probability of a vessel", shrink=0.8)
    guides = [1 - prob[:, :1] for _, prob, *_ in places]

    def draw(k):
        for i, ax in enumerate(axes):
            if k:  # the directions stay the same, so it can continue from the previous frame
                states[i] = diffuse(states[i], guide=guides[i], time=step, **PURE)
            heat = heat_of(states[i])[places[i][-1]]
            pictures[i].set_data(heat)
            if contours[i] is not None:
                contours[i].remove()
            contours[i] = ax.contour(heat, [0.5], colors="white", linewidths=1)
        fig.suptitle(f"pure diffusion, time {k * step:.0f}   (white line = threshold 0.5)")

    FuncAnimation(fig, draw, frames=frames, init_func=lambda: None).save(HERE / "diffusion.gif", PillowWriter(fps=8), dpi=80)
    print("saved", HERE / "diffusion.gif")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    principle()
    places = []
    for title, image_id, y, x in PLACES:
        cut = (slice(y - HALF, y + HALF), slice(x - HALF, x + HALF))
        places.append((title, *prediction(image_id, device), cut))
    heat_figure(places)
    directions_figure(places[0])
    animation(places)
