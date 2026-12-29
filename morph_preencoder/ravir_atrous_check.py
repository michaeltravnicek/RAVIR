# On the processor: +atrous of ravir_small.py before the training.   python ravir_atrous_check.py [older copy of ravir_small.py]
import importlib.util
import sys

import torch
import torch.nn.functional as F

import ravir_small as m

torch.set_num_threads(8)


def new(module, variant):
    m.base.training.SEED = 42
    m.base.set_seed()
    return module.SmallNetwork(variant, 100)


x, count = torch.rand(2, 1, 256, 256), lambda n: sum(p.numel() for p in n.parameters())
plain, net = new(m, "morph4").eval(), new(m, "morph4+atrous").eval()
print("parameters", count(plain), "->", count(net))
with torch.no_grad():
    assert torch.equal(plain(x), net(x)), "not the same start"
    for a, (w, k) in zip(net.pyramid(m.r.Network.features(net, x)[1]), zip(m.WIDTHS, (2, 4, 8, 16))):
        assert a.shape == (2, w, 256 // k, 256 // k)
net.train()
F.cross_entropy(net(x.expand(-1, 3, -1, -1)), (torch.rand(2, 256, 256) * 3).long()).backward()
assert all(bool((l.weight.grad.abs().sum(1) > 0).all()) for l in net.pyramid.last)
for l in net.pyramid.last:
    l.weight.data.normal_(0, 0.1)
net.zero_grad()
F.cross_entropy(net(x.expand(-1, 3, -1, -1)), (torch.rand(2, 256, 256) * 3).long()).backward()
assert all(float(b[0].weight.grad.abs().sum()) > 0 for level in net.pyramid.around for b in level), "an atrous convolution without a gradient"
net.eval()
z = torch.zeros(1, 32, 512, 512, requires_grad=True)  # how far one place of every level sees
for a, k in zip(net.pyramid(z + torch.rand(1, 32, 512, 512)), (2, 4, 8, 16)):
    g = torch.autograd.grad(a[0, :, a.shape[2] // 2, a.shape[3] // 2].sum(), z, retain_graph=True)[0].abs().sum((0, 1))
    y = g.nonzero()[:, 0]
    print(f"   level 1/{k} sees {int(y.max() - y.min() + 1)} pixels")
with torch.no_grad():
    assert net(torch.rand(1, 1, 768, 768)).shape == (1, 3, 768, 768)
    if len(sys.argv) > 1:
        spec = importlib.util.spec_from_file_location("before", sys.argv[1])
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        z = torch.cat([x, (x > 0.8).float(), torch.ones_like(x)], 1)[..., :128, :128]
        for v in ("none0", "conv4", "morph4", "morph4+skip", "morph4+pyramid", "morph4+aux+hint+band"):
            assert torch.equal(new(old, v).train()(z), new(m, v).train()(z)), v
        print("the old variants answer the same")
print("checks passed")
