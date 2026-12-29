# What the pre-encoder learned on RAVIR and what the network behind it answers. Seed 42, held-out pictures 0, 1, 5, 8.
#   python ravir_deep.py --variant none0|morph4|conv4 --seed 42 --folder ravir_whole --save    (first)
#   python crop_ravir.py ; python interpret_ravir.py
# The change x' - x is split exactly: the output of every block is linear (mix, batch normalisation in eval mode, last), so the change is
# the sum over the 4 blocks of the parts of copy, dilation, erosion, closing - x and x - opening, and of the first convolution.
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import ravir_deep as r
from crop_ravir import thin_line, val

HERE = Path(__file__).parent
IDS, OPS = [0, 1, 5, 8], ["kopie", "dilatace", "eroze", "uzavření − x", "x − otevření"]
data = r.WithMaps(val, IDS, False)
MASKS = [np.asarray(val.masks[i]) for i in IDS]
THIN = [thin_line(m) for m in MASKS]


def load(variant: str) -> r.Network:
    net = r.Network(variant)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(HERE / f"results/ravir_whole/{variant}_42_whole.pt").items()})
    return net.cuda().eval()


def beginning(variant: str) -> r.Network:
    """The same network before the training, main() of ravir_deep.py makes it after the same set_seed()."""
    r.base.training.SEED = 42
    r.base.set_seed()
    return r.Network(variant).cuda().eval()


def parts(pre, block, h: Tensor) -> Tensor:
    """[5 operations, H, W]: what each of them adds to x' through this block, without the constants."""
    x = block.reduce(h)
    if hasattr(block.first, "dilate"):
        a, b = block.first.dilate(x), block.second.erode(x)
        inputs = [x, a, b, block.first.erode(a) - x, x - block.second.dilate(b)]
    else:
        a, b = block.first(x).relu(), block.second(x).relu()
        inputs = [x, a, b, block.first(a).relu(), block.second(b).relu()]
    convolution, norm, c = block.mix[0], block.mix[1], x.shape[1]
    scale = norm.weight / (norm.running_var + norm.eps).sqrt()
    out = []
    for k, z in enumerate(inputs):
        y = torch.nn.functional.conv2d(z, convolution.weight[:, k * c:(k + 1) * c]) * scale[None, :, None, None]
        out.append((y * pre.last.weight[0, :, 0, 0][None, :, None, None]).sum(1)[0] * 0.22)
    return torch.stack(out)


@torch.no_grad()
def decompose(net, x: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """[4 blocks, 5 operations, H, W] and the part of the first convolution, medians removed. Checks that the sum is x' - x."""
    pre = net.pre
    h = pre.first((x - 0.45) / 0.22)
    first, rows = (h * pre.last.weight[0, :, 0, 0][None, :, None, None]).sum(1)[0] * 0.22, []
    for block in pre.blocks:
        rows.append(parts(pre, block, h))
        h = h + block(h)
    rows = torch.stack(rows)
    change = (net.features(x)[0] - x)[0, 0]
    rest = change - rows.sum((0, 1)) - first
    assert (rest - rest.mean()).abs().max() < 1e-3, "the parts do not give the change"
    centre = lambda a: a - a.flatten(-2).median(-1).values[..., None, None]
    return centre(rows).cpu().numpy(), centre(first).cpu().numpy()


class Without:
    """Replaces a part of the network by its mean over the picture: a whole block, or one operation in all blocks."""

    def __init__(self, net, block: int | None = None, operation: int | None = None):
        self.hooks = []
        mean = lambda t: t.mean((2, 3), keepdim=True).expand_as(t)
        for i, b in enumerate(net.pre.blocks):
            if operation is None and i == block:
                self.hooks.append(b.register_forward_hook(lambda m, inputs, output: mean(output)))
            if operation is not None:
                def cut(m, inputs):
                    z = inputs[0].clone()
                    c = z.shape[1] // 5
                    z[:, operation * c:(operation + 1) * c] = mean(z[:, operation * c:(operation + 1) * c])
                    return (z,)
                self.hooks.append(b.mix.register_forward_pre_hook(cut))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()


def predict(net, original: bool = False) -> list[np.ndarray]:
    """Probabilities [3, 768, 768] for the four pictures. original: the network gets x instead of x'."""
    pre, out = net.pre, []
    if original:
        net.pre = None
    for i in range(4):
        out.append(r.base.predict(net, data[i][0][None].cuda(), (768, 768))[1])
    net.pre = pre
    return out


def numbers(p: list[np.ndarray]) -> dict[str, float]:
    """Without the voting. thin: centre lines of vessels at most 6 pixels wide, share found and share of the found with the right class."""
    answers = [a.argmax(0) for a in p]
    found = sum(((a > 0) & t).sum() for a, t in zip(answers, THIN)) / sum(t.sum() for t in THIN)
    right = sum(((a == m) & t).sum() for a, m, t in zip(answers, MASKS, THIN)) / sum(((a > 0) & t).sum() for a, t in zip(answers, THIN))
    false = sum(((a > 0) & (m == 0)).sum() for a, m in zip(answers, MASKS)) / sum((a > 0).sum() for a in answers)
    return {"dice": r.base.summary(p, MASKS)["plain"], "thin_found": float(found), "thin_right_class": float(right), "false_share": float(false)}


def different(p, q) -> float:
    """Share of the pixels that are a vessel in at least one answer and have a different class in the other one."""
    a, b = np.stack([x.argmax(0) for x in p]), np.stack([x.argmax(0) for x in q])
    return float((a != b).sum() / ((a > 0) | (b > 0)).sum())


def saved(name: str) -> list[np.ndarray]:
    f = np.load(HERE / f"results/ravir/{name}.npz")
    return [f["prob"][list(f["index"]).index(i)].astype(np.float32) for i in IDS]


def main() -> None:
    out, arrays = {"answers": {}, "different": {}, "without": {}, "learned": {}, "parts": {}}, {}
    nets = {v: load(v) for v in ("none0", "morph4", "conv4")}
    p = {v: predict(net) for v, net in nets.items()}
    for v in nets:
        out["answers"][v] = numbers(p[v])
        arrays[f"p_{v}"] = np.stack(p[v]).astype(np.float16)
    for v in ("none0", "morph4", "conv4"):  # other seeds of the finished runs, the usual size of a difference
        for s in (42, 1, 2):
            out["answers"][f"{v}_{s}_earlier"] = numbers(saved(f"{v}_{s}"))
    out["different"] = {"none0 : morph4": different(p["none0"], p["morph4"]), "none0 : conv4": different(p["none0"], p["conv4"]),
                        "none0 seeds 42 : 1": different(saved("none0_42"), saved("none0_1")), "none0 seeds 1 : 2": different(saved("none0_1"), saved("none0_2")),
                        "none0 seeds 42 : 2": different(saved("none0_42"), saved("none0_2")), "none0 repeated": different(p["none0"], saved("none0_42")),
                        "morph4 repeated": different(p["morph4"], saved("morph4_42"))}
    for v in ("morph4", "conv4"):
        net, rows = nets[v], {}
        rows["the whole pre-encoder"] = predict(net, original=True)
        arrays[f"p_{v}_original"] = np.stack(rows["the whole pre-encoder"]).astype(np.float16)
        for b in range(4):
            with Without(net, block=b):
                rows[f"block {b + 1}"] = predict(net)
        for k in range(5):
            with Without(net, operation=k):
                rows[f"operation {k}"] = predict(net)
        out["without"][v] = {k: {**numbers(q), "changed": different(p[v], q)} for k, q in rows.items()}
        total, change = [], []
        for i in range(4):
            x = data[i][0][None].cuda()
            a, first = decompose(net, x)
            with torch.no_grad():
                c = (net.features(x)[0] - x)[0, 0].cpu().numpy()
            c = c - np.median(c)
            total.append(a.astype(np.float16)), change.append(c.astype(np.float16))
            m, t = MASKS[i] > 0, THIN[i]
            out["parts"].setdefault(v, []).append({"by operation": np.abs(a.sum(0)).mean((1, 2)).tolist(), "by block": np.abs(a.sum(1)).mean((1, 2)).tolist(),
                                                   "first": float(np.abs(first).mean()), "all": float(np.abs(c).mean()), "std of x": float(x.std()),
                                                   "vessel": float(np.abs(c)[m].mean()), "thin": float(np.abs(c)[t].mean()), "elsewhere": float(np.abs(c)[~m].mean()),
                                                   "vessel signed": float(c[m].mean()), "elsewhere signed": float(c[~m].mean()),
                                                   "correlation with x": float(np.corrcoef(c.ravel(), x.cpu().numpy().ravel())[0, 1])})
        arrays[f"parts_{v}"], arrays[f"change_{v}"] = np.stack(total), np.stack(change)
        old, new = dict(beginning(v).pre.named_parameters()), dict(net.pre.named_parameters())
        out["learned"][v] = {k: {"moved": float((new[k] - old[k]).norm() / old[k].norm().clamp(min=1e-9)), "norm": float(new[k].norm())} for k in new}
        for k in new:
            if k.endswith(("first.weight", "second.weight")) and "blocks" in k:
                arrays[f"new_{v}_{k}"], arrays[f"old_{v}_{k}"] = new[k].detach().cpu().numpy(), old[k].detach().cpu().numpy()
    arrays["x"] = np.stack([data[i][0][0].numpy() for i in range(4)])
    folder = HERE / "results/ravir_interpret"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "arrays.npz", masks=np.stack(MASKS), thin=np.stack(THIN), **arrays)
    (folder / "numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
