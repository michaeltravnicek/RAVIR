# Is the training repeatable? The gradient of the same input computed 20 times, then whole trainings with the same seed.
import json
import sys
from pathlib import Path

import torch

from blocks import TopHats, dilate
from toy import make
from train import fast_dilate, run

x = make(16, 5)[0].cuda()
for name, d in (("compiled, scatter_add_", fast_dilate), ("unfold + amax", dilate)):
    t = TopHats(True, d).cuda()
    weight = torch.randn(16, 7, 128, 128, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    grads, outs = [], []
    for _ in range(20):
        t.zero_grad()
        out = t(x)
        (out * weight).sum().backward()
        outs.append(out.detach().clone())
        grads.append(torch.cat([p.grad.flatten() for p in t.parameters()]).clone())
    spread = (torch.stack(grads) - grads[0]).abs().max().item()
    print(name, "| output the same:", all(torch.equal(o, outs[0]) for o in outs), "| gradient the same:",
          all(torch.equal(g, grads[0]) for g in grads), "| largest difference", spread, "of", grads[0].abs().max().item(), flush=True)
test = tuple(part.cuda() for part in make(128, 20_000))
results = {}
for arm, lr, b in (("morph_conv", 0.02, 0.03), ("conv", 0.05, 0.03), ("none", 0.06, 0.0)):
    for _ in range(int(sys.argv[1]) if arm != "none" else 2):
        results.setdefault(arm, []).append(run(arm, True, 16, 100, lr, b, test)[1]["dice"])
        print(arm, results[arm], flush=True)
        (Path(__file__).parent / "results/repeat.json").write_text(json.dumps(results))
