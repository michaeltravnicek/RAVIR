# Pictures for the report: one test picture through the networks of the first seed (frozen encoder, 16 pictures).
import json
from pathlib import Path

import numpy as np
import torch

from toy import make
from train import Network

HERE = Path(__file__).parent
X, Y = make(8, 10_000)
INDEX = 2


@torch.no_grad()
def main() -> None:
    x, out = X[INDEX:INDEX + 1].cuda(), {"input": X[INDEX, 0].numpy(), "mask": Y[INDEX].numpy()}
    for pictures in (16, 2048):
        for arm in ("none", "morph", "morph_conv", "conv"):
            file = next((HERE / "results/final").glob(f"{arm}_1_{pictures}_0_*.json"))
            net = Network(arm, True).cuda().eval()
            net.load_state_dict(torch.load(file.with_suffix(".pt")))
            out[f"answer_{arm}_{pictures}"] = net(x).argmax(1)[0].cpu().numpy()
            if net.block is not None:
                new = net.block(x)
                out[f"new_{arm}_{pictures}"] = new[0].cpu().numpy()
                out[f"change_{arm}_{pictures}"] = (new - x).abs().amax(1)[0].cpu().numpy()
                out[f"maps_{arm}_{pictures}"] = net.block.maps(x)[0].cpu().numpy()
            if arm == "morph":
                for name in ("white", "black"):
                    for i, w in enumerate(getattr(net.block.tophats, name)):
                        out[f"element_{name}_{i}_{pictures}"] = w.cpu().numpy()
    np.savez(HERE / "results/pictures.npz", **out)


if __name__ == "__main__":
    main()
