# Compares variants on training seeds 100+ and on 64 pictures which are not used in the final test.
# usage: tune.py variant pictures seed
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/michael/RAVIR/morph_inception")
import spreading as s
variant, pictures, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(2)
net = s.train(variant, pictures, seed)
x, y = s.batch(64, 20_000)
with torch.no_grad():
    out = torch.cat([net(p.cuda()).cpu() for p in x.split(16)])
r = s.scores(out, y)
print(variant, pictures, seed, *(f"{k} {v:.3f}" for k, v in r.items()), *(f"{n} {p.item():.2f}" for n, p in net.named_parameters() if p.numel() == 1))
