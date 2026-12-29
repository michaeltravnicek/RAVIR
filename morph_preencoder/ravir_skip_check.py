# On the processor: +skip and +zoom of ravir_small.py before the training. An older copy of ravir_small.py can be given to compare the old variants.
import importlib.util
import sys

import torch

import ravir_small as m

base, h = m.base, m.h
torch.set_num_threads(6)


def new(module, variant):
    base.training.SEED = 42
    base.set_seed()
    return module.SmallNetwork(variant, 100)


x = torch.rand(1, 1, 128, 128)
plain, skip = new(m, "morph4").eval(), new(m, "morph4+skip").eval()
count = lambda n: sum(p.numel() for p in n.parameters())
assert (count(plain), count(skip)) == (417820, 417820 + 96)
assert all(torch.equal(v, skip.state_dict()[k]) for k, v in plain.state_dict().items())
with torch.no_grad():
    assert torch.equal(plain(x), skip(x))
y = (torch.rand(1, 128, 128) * 3).long()
skip.train()
torch.nn.functional.cross_entropy(skip(x.expand(-1, 3, -1, -1)), y).backward()
print("gradient of the 96 weights", float(skip.around.weight.grad.abs().sum()), "all of them", bool((skip.around.weight.grad != 0).all()))
skip.eval()
skip.load_state_dict(plain.state_dict(), strict=False)  # the training step changed the running statistics
skip.around.weight.data.normal_()
with torch.no_grad():
    assert not torch.equal(plain(x), skip(x))
    skip.pre = plain.pre = None
    assert torch.equal(plain(x), skip(x))
c = base.TrainingConfig(encoder="conv_unet", image_size=1152, crop_size=512)
g, k = h.WithMask(base.SampleDataset(base.DATA, 1152, base.train_transform(c)), [2], False)[0]
e = m.r.WithMaps(base.SampleDataset(base.DATA.parent / "own_test", 1152, base.val_transform(c)), [0], False)[0][0]
print("zoom: crop", tuple(g.shape), tuple(k.shape), k.unique().tolist(), "evaluation", tuple(e.shape))
assert g.shape == (3, 512, 512) and e.shape == (1, 1152, 1152)
answer = base.predict(new(m, "morph4+zoom"), e[None], (768, 768))[1]
print("answer", answer.shape)
assert answer.shape == (3, 768, 768) and count(new(m, "morph4+zoom")) == 417820
if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("before", sys.argv[1])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for v in ("none0", "conv4", "morph4", "morph4+aux", "conv4+aux+thin+hint", "morph4+aux+hint+band"):
        z = torch.cat([x, (x > 0.8).float(), torch.ones_like(x)], 1)
        a, b = new(old, v).train(), new(m, v).train()
        assert torch.equal(a(z), b(z)), v
    print("the old variants answer the same")
print("checks passed")
