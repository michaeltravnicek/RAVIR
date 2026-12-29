# On the processor: +pyramid of ravir_small.py before the training.   python ravir_pyramid_check.py [older copy of ravir_small.py]
import importlib.util
import sys

import torch
import torch.nn.functional as F

import ravir_small as m

torch.set_num_threads(6)


def new(module, variant):
    m.base.training.SEED = 42
    m.base.set_seed()
    return module.SmallNetwork(variant, 100)


x, count = torch.rand(2, 1, 128, 128), lambda n: sum(p.numel() for p in n.parameters())
for kind in ("morph4", "conv4"):
    plain, net = new(m, kind).eval(), new(m, kind + "+pyramid").eval()
    print(kind, "parameters", count(plain), "->", count(net))
    assert count(net) - count(plain) == 96 * (16 + 32 + 64 + 128)
    with torch.no_grad():
        assert torch.equal(plain(x), net(x)), "not the same start"
        maps = m.r.Network.features(net, x)[1]
        print("   added:", [tuple(a.shape) for a in net.pyramid(maps)])
    net.train()
    loss = F.cross_entropy(net(x.expand(-1, 3, -1, -1)), (torch.rand(2, 128, 128) * 3).long())
    loss.backward()
    assert all(bool((l[1].weight.grad.abs().sum(1) > 0).all()) for l in net.pyramid.levels), "a level without a gradient"
    net.eval()
    with torch.no_grad():
        before = net(x)
        for i, l in enumerate(net.pyramid.levels):
            l[1].weight.normal_(0, 0.1)
            after = net(x)
            assert not torch.equal(before, after), f"level {i} does nothing"
            before = after
        assert net(torch.rand(1, 1, 768, 768)).shape == (1, 3, 768, 768)
        a = net.unet((x - 0.45) / 0.22)
        net.pre = None
        assert torch.equal(net(x), a)
if len(sys.argv) > 1:
    spec = importlib.util.spec_from_file_location("before", sys.argv[1])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    z = torch.cat([x, (x > 0.8).float(), torch.ones_like(x)], 1)
    for v in ("none0", "conv4", "morph4", "morph4+skip", "morph4+aux+hint+band"):
        assert torch.equal(new(old, v).train()(z), new(m, v).train()(z)), v
    print("the old variants answer the same")
print("checks passed")
