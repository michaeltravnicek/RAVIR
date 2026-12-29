# What happens inside the deep morphological network (MorphUNet) on RAVIR, fold 1, compared with the same network with convolutions.
#   python interpret_unet.py morph_unet ../cv_runs/9_morph_unet        python interpret_unet.py conv_unet ../cv_runs/9_conv_unet_fold1_seed42
# 1. the answers, 2. the Dice when one kind of operation is replaced by its mean (in the whole network and in every level),
# 3. the maps of the first blocks, 4. the learned structuring elements and those from the beginning. Where it looks is in occlude_unet.py.
import json
import sys
from pathlib import Path

import numpy as np
import torch

import ravir_deep as r
from crop_ravir import thin_line
from interpret_ravir import IDS, MASKS, THIN, different, numbers

HERE = Path(__file__).parent
OUT = HERE / "results/unet"
from evaluation import predict as predict_picture  # noqa: E402
from morph_network import MorphUNet  # noqa: E402

LEVELS = [f"down.{i}" for i in range(5)] + [f"up.{i}" for i in range(4)]
crop = json.loads((HERE / "results/ravir_crop.json").read_text())
val512 = r.base.SampleDataset(r.base.DATA, 512, r.base.val_transform(r.base.TrainingConfig(encoder="morph_unet", image_size=512)))
PICTURES = [val512[i][0] for i in IDS]


def load(kind: str, folder: Path):
    net = MorphUNet(morphological=kind == "morph_unet")
    net.load_state_dict(torch.load(folder / "fold1.pt", map_location="cpu"))
    return net.cuda().eval()


@torch.no_grad()
def predict(net) -> list[np.ndarray]:
    return [predict_picture(net, x[None].cuda(), (768, 768))[1] for x in PICTURES]


class Without:
    """One of the 5 inputs of every `mix` (copy, dilation, erosion, closing - x, x - opening) replaced by its mean over the picture."""

    def __init__(self, net, operation: int, level: str | None = None):
        def cut(m, inputs):
            z = inputs[0].clone()
            c = z.shape[1] // 5
            z[:, operation * c:(operation + 1) * c] = z[:, operation * c:(operation + 1) * c].mean((2, 3), keepdim=True)
            return (z,)
        self.hooks = [m.register_forward_pre_hook(cut) for n, m in net.named_modules()
                      if n.endswith(".mix") and (level is None or n.startswith(level + "."))]
        assert len(self.hooks) == (18 if level is None else 2)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()


def main() -> None:
    kind, folder = sys.argv[1], Path(sys.argv[2])
    net = load(kind, folder)
    p = predict(net)
    out = {"answers": numbers(p), "parameters": sum(q.numel() for q in net.parameters()), "without": {}, "without in a level": {}}
    for k in range(5):
        with Without(net, k):
            q = predict(net)
        out["without"][k] = {**numbers(q), "changed": different(p, q)}
        for level in LEVELS:
            with Without(net, k, level):
                q = predict(net)
            out["without in a level"][f"{level} {k}"] = {"dice": r.base.summary(q, MASKS)["plain"], "changed": different(p, q)}
    arrays = {"p": np.stack(p).astype(np.float16)}

    # maps of the first block, crop picture, in the resolution 512
    i, seen = IDS.index(crop["picture"]), {}
    hooks = [net.down[0][j].mix.register_forward_pre_hook(lambda m, z, j=j: seen.__setitem__(f"mix{j}", z[0][0].cpu())) for j in range(2)]
    hooks += [m.register_forward_hook(lambda m, z, o, n=n: seen.__setitem__(n, o[0].cpu())) for n, m in net.named_modules() if n in LEVELS]
    with torch.no_grad():
        net(PICTURES[i][None].cuda())
    for h in hooks:
        h.remove()
    arrays |= {f"maps_{n}": a.float().numpy().astype(np.float16) for n, a in seen.items()}

    torch.manual_seed(42)
    old = dict(MorphUNet(morphological=kind == "morph_unet").named_parameters())
    for n, q in net.named_parameters():
        if n.endswith((".first.weight", ".second.weight")):
            arrays[f"new_{n}"], arrays[f"old_{n}"] = q.detach().cpu().numpy(), old[n].detach().numpy()

    np.savez_compressed(OUT / f"{folder.name}.npz", **arrays)
    (OUT / f"{folder.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "without in a level"}, indent=1))
    table = np.array([[out["without in a level"][f"{l} {k}"]["dice"] for k in range(5)] for l in LEVELS]) - r.base.summary(p, MASKS)["plain"]
    print("Dice change, rows = levels, columns = copy, dilation, erosion, closing - x, x - opening")
    for l, row in zip(LEVELS, table):
        print(l, row.round(4))


if __name__ == "__main__":
    main()
