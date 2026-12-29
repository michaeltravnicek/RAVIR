# usage: diagnose.py seed pictures variant
# What is different in the runs of geo_morph which learned nothing: price, gain and the evidence that enters the spreading.
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/michael/RAVIR/morph_inception")
import spreading as s

torch.set_num_threads(2)
seed, pictures = int(sys.argv[1]), int(sys.argv[2])
x, y = (p.cuda() for p in s.batch(pictures, seed))
vx, vy = (p.cuda() for p in s.batch(64, 20_000))
torch.manual_seed(seed)
net = s.make(sys.argv[3]).cuda()
opt = torch.optim.Adam(net.parameters(), 0.005)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2000)
for step in range(2001):
    if step % 250 == 0:
        net.eval()
        with torch.no_grad():
            logits = net.cnn(vx)
            p = logits.softmax(1)
            d = (p[:, 1] - p[:, 2]).abs()
            vessel = vy > 0
            begin = torch.zeros_like(vessel); begin[:, :, :7] = True
            out = torch.cat([net(a) for a in vx.split(16)])
        g = net.geo
        print(f"{seed} {step:4d} swapped {s.scores(out, vy)['swapped']:.3f} without spreading {s.scores(logits, vy)['swapped']:.3f} gain {g.gain.tolist()[0]:.2f} "
              f"{g.gain.tolist()[1]:.2f} price side {g.price[0, 1, 2].item():.3f} centre {g.price[0, 1, 1].item():.3f} evidence beginning "
              f"{d[vessel & begin].mean():.2f} elsewhere {d[vessel & ~begin].mean():.2f}", flush=True)
        net.train()
    i = torch.randint(0, len(x), (8,), device="cuda")
    loss = F.cross_entropy(net(x[i]), y[i], weight=x.new_tensor([1.0, 3.0, 3.0]))
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
