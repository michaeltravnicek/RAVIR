# On the processor, only training pictures: does the gradient reach the blocks, and does the block learn vessels in the 210 steps of the training?
#   python ravir_aux_check.py morph4 0.001
import sys, time
import numpy as np, torch
import ravir_aux as a, ravir_deep as r
torch.set_num_threads(4)
kind, lr = sys.argv[1], float(sys.argv[2])
config = r.base.TrainingConfig(encoder="sloctolyzer", image_size=768, batch_size=1, accumulation_steps=2)
data = r.base.SampleDataset(r.base.DATA, 768, r.base.val_transform(config))
ids = [int(i) for i in list(r.base.KFold(5, shuffle=True, random_state=42).split(range(18)))[0][0]]
fit, look = ids[:-3], ids[-3:]  # 11 to learn from, 3 to look at; none of them is one of the held-out ones
r.base.training.SEED = 42; r.base.set_seed()
net = a.AuxNetwork(kind + "+aux"); pre = net.pre
plain = r.Network(kind); r.base.set_seed(); plain = r.Network(kind); r.base.set_seed(); again = a.AuxNetwork(kind + "+aux")
assert all(torch.equal(p, dict(again.pre.named_parameters())[n]) for n, p in plain.pre.named_parameters()), "another beginning than without aux"
begin = {n: p.detach().clone() for n, p in pre.named_parameters()}
pic = {i: ((data[i][0][:1] * 0.229 + 0.485).clamp(0, 1), data[i][1]) for i in ids}
g = a.groups(torch.nn.ModuleList([pre]), lr)
assert sum(len(q["params"]) for q in g) == len(list(pre.parameters()))
opt = torch.optim.AdamW(g, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [q["lr"] for q in g], pct_start=0.1, total_steps=210)
rng, t = np.random.default_rng(0), time.time()
def crop(i):
    y, x = rng.integers(0, 768 - 96, 2); im, m = pic[i]
    return im[:, y:y+96, x:x+96], m[y:y+96, x:x+96]
net.train()
for step in range(210):
    ims, ms = zip(*(crop(int(rng.choice(fit))) for _ in range(4)))
    net.features(torch.stack(ims)); loss = a.vessel_loss(a.AuxNetwork.latest, torch.stack(ms).long()); loss.backward()
    if step in (20, 100): print("step", step, f"{time.time()-t:.0f} s", round(loss.item(), 3), flush=True)
    if step == 0: print("first gradient of the blocks", round(float(sum(p.grad.norm()**2 for n, p in pre.named_parameters() if "blocks" in n and p.grad is not None)**.5), 4))
    opt.step(); opt.zero_grad(); sched.step()
net.eval(); out = []
with torch.no_grad():
    for i in look:
        h = net.features(pic[i][0][None])[1]; p = pre.aux(h).sigmoid()[0, 0].numpy(); v = pic[i][1].numpy() > 0; x = 1 - pic[i][0][0].numpy()
        from sklearn.metrics import roc_auc_score as auc
        q = p > 0.5
        out.append([auc(v.ravel(), p.ravel()), auc(v.ravel(), x.ravel()), 2 * (q & v).sum() / (q.sum() + v.sum())])
moved = [float((p - begin[n]).norm() / begin[n].norm()) for n, p in pre.named_parameters() if n.endswith(("first.weight", "second.weight")) and "blocks" in n]
print(kind, lr, "AUC of the map, of the dark picture, Dice of the map", np.mean(out, 0).round(3), "loss", round(loss.item(), 3), "elements/kernels moved", np.round(moved, 2), f"{time.time()-t:.0f} s")
