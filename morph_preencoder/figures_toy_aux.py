# What the pre-encoder does with one generated test picture, with and without the auxiliary output (seed 0). results/aux_final/co_se_naucil.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

import toy_aux as t
from figures_common import show
from toy import make

R = t.deep.HERE / "results"
x, y = make(8, 30_000)
x, y = x[1:2], y[1].numpy()
nets = {}


def repair(net):
    """The file is in half precision and some statistics of the batch normalisation did not fit: those of the encoder are the pretrained ones,
    those of one decoder layer are computed again from the 16 training pictures. The Dice below checks it (0.8816 before saving)."""
    state = torch.load(t.deep.Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
    buffers = dict(net.unet.encoder.named_buffers())
    for k, v in state.items():
        if "running" in k:
            buffers[k].copy_(v)
    layer = net.unet.decoder.blocks[0].conv1[1]
    layer.reset_running_stats()
    layer.momentum = None  # a plain average
    layer.train()
    a = make(16, 1000)[0]
    with torch.no_grad():
        for k in range(4):
            net.unet((net.pre(a.rot90(k, (-2, -1)))[0] - net.mean) / net.std)
    layer.eval()


for name, file in (("morph4", next((R / "final4").glob("morph4_0_16_0_*.pt"))), ("morph4+aux", next((R / "aux_final").glob("morph4+aux_0_*_whole.pt")))):
    net = t.AuxNetwork(name, 0)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(file, map_location="cpu").items()})
    nets[name] = net.eval()
    if "aux" in name:
        with torch.no_grad():
            repair(net)
        many, truth = make(256, 30_000)
        with torch.no_grad():
            found = torch.cat([net.unet((net.pre(p)[0] - net.mean) / net.std).argmax(1) for p in many.split(32)])
        print("Dice after the repair", t.score(found, truth))
with torch.no_grad():
    change = {k: (n.pre(x)[0] - x)[0].numpy() for k, n in nets.items()}
    own = nets["morph4+aux"].pre.logits.softmax(1)[0].numpy()
    answer = {k: n.unet(((n.pre(x)[0] - n.mean) / n.std))[0].argmax(0).numpy() for k, n in nets.items()}
for k, c in change.items():
    m = np.abs(c - np.median(c, (1, 2), keepdims=True)).mean(0)
    print(k, "change in objects / elsewhere %.1f" % (m[y > 0].mean() / m[y == 0].mean()))
colours = ListedColormap(["#101010", "#f5d547", "#4a90e2"])
fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.2), layout="constrained")
show(axes[0, 0], x[0, 0].numpy(), "vstup"), show(axes[1, 0], y, "správně: světlé a tmavé objekty", cmap=colours, vmin=0, vmax=2)
for j, (k, title) in enumerate((("morph4", "BEZ pomocného výstupu"), ("morph4+aux", "S pomocným výstupem")), 1):
    c = change[k] - np.median(change[k], (1, 2), keepdims=True)
    c = c[np.abs(c).mean((1, 2)).argmax()]  # the channel which changed the most
    top = np.percentile(np.abs(c), 99.7)
    show(axes[0, j], c, f"{title}\nco přidá do obrázku", cmap="RdBu_r", vmin=-top, vmax=top)
    show(axes[1, j], answer[k], "odpověď celé sítě", cmap=colours, vmin=0, vmax=2)
show(axes[0, 3], own[1] - own[2], "vlastní mapa pre-encoderu\nsvětlý (červená), tmavý objekt (modrá)", cmap="RdBu_r", vmin=-1, vmax=1)
show(axes[1, 3], own.argmax(0), "odpověď samotného pre-encoderu", cmap=colours, vmin=0, vmax=2)
fig.savefig(R / "aux_final/co_se_naucil.png", dpi=110)
