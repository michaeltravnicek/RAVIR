# Known answers for the choice: a gradient made from two candidate maps has to give back these two.
import torch
from toy import make
from twice import CANDIDATES, Operations, choose, new_network
x = make(16, 7)[0].cuda()
block = Operations(CANDIDATES).cuda()
maps = block.maps(x).detach()
noise = torch.randn(16, 3, 128, 128, device="cuda") * maps.std() * 2
for a, b in ((1, 4), (0, 13), (8, 11), (12, 14)):
    g = torch.zeros(16, 3, 128, 128, device="cuda")
    g[:, 0], g[:, 2] = -3 * maps[:, a] / maps[:, a].std(), 2 * maps[:, b] / maps[:, b].std()
    print((a, b), "->", choose(g + noise, x, list(range(15)))[0])
net = new_network(0).eval(); before = net(x); net.block = block; print("start identity", (net(x) - before).abs().max().item())
from blocks import TopHats, dilate
t = TopHats(False).cuda()(x); print("same as top-hats", (t[:, :6] - maps[:, :6]).abs().max().item())
