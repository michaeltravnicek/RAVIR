# Checks before the first training: known answers of the operations, start identity, gradients, sizes.
import cv2, numpy as np, torch
from blocks import PreEncoder, TopHats, disc
from toy import make
from train import Network

x, y = make(8, 5)
t = TopHats(False)(x)
for i, k in enumerate((3, 5, 9)):
    e = (disc(k) == 0).numpy().astype(np.uint8)
    for j, kind in ((i, cv2.MORPH_TOPHAT), (3 + i, cv2.MORPH_BLACKHAT)):
        ref = np.stack([cv2.morphologyEx(p[0].numpy(), kind, e) for p in x])
        print(k, kind, "max difference from OpenCV", abs(ref - t[:, j].numpy()).max())
base = Network("none", True, 3).cuda().eval()
for arm in ("fixed", "morph", "morph_conv", "conv"):
    net = Network(arm, True, 3).cuda().eval()
    d = (net(x.cuda()) - base(x.cuda())).abs().max().item()
    n = sum(p.numel() for p in net.block.parameters() if p.requires_grad)
    torch.nn.init.normal_(net.block.s, std=0.1)
    net(x.cuda()).square().mean().backward()
    g = {k: f"{p.grad.abs().sum().item():.2g}" for k, p in net.block.named_parameters() if p.requires_grad}
    print(arm, "start identity", d, "parameters", n, g)
print("share of object pixels", [(y == c).float().mean().item() for c in (1, 2)])
for i, name in enumerate(["w3", "w5", "w9", "b3", "b5", "b9", "grad"]):
    c = 1 if i < 3 else 2
    print(name, "inside objects", t[:, i][y == c].mean().item(), "elsewhere", t[:, i][y == 0].mean().item())
cv2.imwrite("/tmp/claude-1000/s/907821225147/scratchpad/toy.png", np.vstack([np.hstack([np.kron(x[i, 0].numpy() * 255, np.ones((4, 4))),
            np.kron(y[i].numpy() * 127, np.ones((4, 4)))]) for i in range(2)]))
