# On the processor, one crop of a training picture.
import numpy as np, torch
import ravir_aux as a, ravir_deep as r, ravir_hint as h
torch.set_num_threads(3)
c = r.base.TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
d = r.base.SampleDataset(r.base.DATA, 768, r.base.train_transform(c))
x, m = h.WithMask(d, [2, 3], False)[0]
assert x.shape[0] == 3 and h.WithMask(d, [0, 1, 5, 8], False)[0][0].shape[0] == 1
w, v = x[2].numpy(), m.numpy() > 0
print("weights of vessels mean %.3f, 5 to 95 %%: %.2f to %.2f" % (w[v].mean(), *np.percentile(w[v], (5, 95))), "background", np.unique(w[~v]))
big = w[v] < np.median(w[v]); print("picture shapes", x.shape, m.shape)
ys, xs = np.nonzero(v); y0, x0 = min(ys[len(ys)//2], 511), min(xs[len(xs)//2], 511)
x, m = x[None, :, y0:y0+256, x0:x0+256], m[None, y0:y0+256, x0:x0+256].long()
def new(cls, name): r.base.training.SEED = 42; r.base.set_seed(); n = cls(name); n.pre.scale.data.fill_(0.5); return n
A, H = new(a.AuxNetwork, "morph4+aux"), new(h.HintNetwork, "morph4+aux+thin+hint")
assert all(torch.equal(p, q) for p, q in zip(A.pre.state_dict().values(), H.pre.state_dict().values()))
with torch.no_grad():
    A.eval(); H.eval(); e = (A.features(x[:, :1])[0] - H.features(x[:, :1])[0]).abs().max()
    print("evaluation without the mask, the same as aux:", float(e))
    assert e == 0
z = torch.randn(1, 1, 256, 256)
assert torch.allclose(h.vessel_loss(z, m, torch.ones(1, 256, 256)), a.vessel_loss(z, m), atol=1e-5)
H.train(); H.mask = x[:, 1:2]; shares = []
for H.step in (0, 147, 294, 400): shares.append(round(H.share(), 3))
H.step = 0; start, _ = H.features(x[:, :1]); H.step = 400; end, _ = H.features(x[:, :1])
print("share of the mask in the steps 0, 147, 294, 400:", shares)
inside, plain = x[0, 1] > 0, r.Network.features(H, x[:, :1])[0]
print("added at the start: vessels %.3f, elsewhere %.3f; at the end: %.3f, %.3f" % tuple(float((q - plain)[0, 0][k].mean()) for q in (start, end) for k in (inside, ~inside)))
end.sum().backward(); assert H.pre.aux.weight.grad is not None
print("checks passed")
