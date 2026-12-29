# Seconds of one training step (2 pictures 512 x 512) of the networks, after the compilation.
import sys, time
import torch
import lines
for name, net in (("round morph", lines.RoundUNet(True)), ("line morph", lines.LineUNet(True)), ("round conv", lines.RoundUNet(False)), ("line conv", lines.LineUNet(False))):
    net, x = net.cuda(), torch.randn(int(sys.argv[1]), 3, 512, 512, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    for i in range(8):
        if i == 3:
            torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", enabled=False):
            net(x).square().mean().backward()
    torch.cuda.synchronize()
    print(name, round((time.time() - t) / 5, 3), "s, max MiB", torch.cuda.max_memory_allocated() // 2 ** 20, flush=True)
    del net; torch.cuda.empty_cache()
