# On the processor: the band hint of one crop, how much of the vessels it covers and how well one erosion turns it back to the mask. Picture results/ravir_small_test/3_napoveda.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import ravir_small as m

h, base = m.h, m.base
c = base.TrainingConfig(encoder="conv_unet", image_size=768, crop_size=512)
base.set_seed()
d = h.WithMask(base.SampleDataset(base.DATA, 768, base.train_transform(c)), [2, 3], False)
x = d[0][0][None]
mask, g = x[:, 1:2], torch.Generator().manual_seed(42)
b, whole = m.band(mask, g), m.dilate(mask, m.TARGET)
assert set(b.unique().tolist()) <= {0.0, 1.0} and b.shape == mask.shape
keep = lambda u, v: float((u * v).sum() / v.sum())
dice = lambda u, v: float(2 * (u * v).sum() / (u.sum() + v.sum()))
erode = lambda u, r: 1 - m.dilate(1 - u, r)
print("vessel pixels under the band %.3f (without missing squares it would be about 1, 20 %% are missing)" % keep(b, mask), "area mask %.3f band %.3f" % (mask.mean(), b.mean()))
print("one erosion back to the mask, the best radius: fixed band Dice %.3f, this band Dice %.3f" % tuple(max(dice(erode(u, r), mask) for r in range(3, 9)) for u in (whole, b)))
for v in ("morph4+aux+hint", "morph4+aux+hint+band"):
    base.training.SEED = 42
    base.set_seed()
    n = m.SmallNetwork(v, 100).train()
    n.pre.scale.data.fill_(-1.0)
    s = x[..., :128, :128]
    out = n(s)
    loss = h.make_loss("usual")(out, (s[:, 1] > 0).long())
    loss.backward()
    print(v, "loss %.3f" % loss.item(), "gradient of the aux layer", float(n.pre.aux.weight.grad.abs().sum()) > 0, "share", n.share(), "region", None if n.region is None else "%.3f" % n.region.mean())
    assert (n.region is not None) == ("band" in v)
    n.eval()
    with torch.no_grad():
        first = n(s[:, :1])
        n.mask = None
        assert torch.equal(first, n(s[:, :1]))  # the answer does not use the mask
gray = x[0, 0].numpy()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), layout="constrained")
squares = (torch.rand(1, 1, 16, 16, generator=g) > h.MISSING).float().repeat_interleave(32, 2).repeat_interleave(32, 3)
for ax, p, t in zip(axes, (None, mask * squares, b), ("výřez snímku", "dosavadní nápověda: přesná maska", "nová nápověda: pás kolem cév")):
    y = gray if p is None else gray - 0.22 * (p - p.mean())[0, 0].numpy()
    ax.imshow(y, cmap="gray", vmin=0, vmax=1)
    ax.set_title(t, fontsize=14)
    ax.axis("off")
fig.savefig(m.r.HERE / "results/ravir_small_test/3_napoveda.png", dpi=80)
