# Known answers of the area opening, start identity, sizes of the variants, speed and memory.
import time
import cv2, numpy as np, torch
from skimage.morphology import area_opening
from sklearn.metrics import average_precision_score as ap
from toy import make
from train import Network
from trees import AREAS, area_top_hats
from deep import DeepNetwork, data, paste, run
x, y = make(64, 555)
image = cv2.GaussianBlur(x[0, 0].numpy().astype(np.float64), (0, 0), 0.7)
print("difference from scikit-image", max(abs(area_top_hats(x[0, 0].numpy())[i] - (image - area_opening(image, a, connectivity=2))).max() for i, a in enumerate(AREAS)))
t = time.time(); m = np.stack([area_top_hats(i) for i in x[:, 0].numpy()]); print("ms per picture", (time.time() - t) / 64 * 1000)
from blocks import TopHats
top = TopHats(False)(x).numpy()
for name, a, b in [("disc top-hats 5", top[:, 1], top[:, 4])] + [(f"area {v}", m[:, i], m[:, 3 + i]) for i, v in enumerate(AREAS)]:
    print(name, "as a detector %.3f" % ap((y > 0).numpy().ravel(), np.maximum(a, b).ravel()))
xc, base = x[:4].cuda(), Network("none", False, 3).cuda().eval()
full = torch.cat([x[:4], torch.from_numpy(m[:4])], 1).cuda()
for v in ("none0+skip+tree", "morph1", "conv1", "morph4+skip+tree", "conv4+skip+tree", "choice4", "gated4", "morph8", "conv8"):
    net = DeepNetwork(v, 3).cuda().eval()
    print(v, "start identity", (net(full) - base(xc)).abs().max().item(), "parameters", sum(p.numel() for q in (net.pre, net.around) if q for p in q.parameters()))
a, b = paste(x[:8].cuda(), y[:8].cuda()); print("objects before and after paste", (y[:8] > 0).sum().item(), (b > 0).sum().item())
cv2.imwrite("/tmp/claude-1000/s/907821225147/scratchpad/paste.png", np.hstack([np.kron(v, np.ones((4, 4))) for v in (x[0, 0].numpy() * 255, a[0, 0].cpu().numpy() * 255, b[0].cpu().numpy() * 127.0, m[0, 1] * 1000, m[0, 4] * 1000)]).clip(0, 255).astype(np.uint8))
test = data(32, 777, True)
for v in ("morph4+skip", "conv4+skip", "choice4+skip", "morph8+skip"):
    r = run(v, False, 16, 100, 0.03, 0.003, test, steps=100)[1]; r2 = run(v, False, 16, 100, 0.03, 0.003, test, steps=100)[1]
    print(v, "100 steps", r["seconds"], r2["seconds"], "s", r["gb"], "GB")
