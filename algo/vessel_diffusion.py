# Description:
# Anisotropic diffusion of the predicted probabilities along the vessels (coherence-enhancing diffusion, Weickert 1999).
# The probability is heat: du/dt = div(D grad u). The tensor D lets it flow along the vessel and almost not across it,
# so weak places of a vessel are filled from its neighbouring parts and the edges stay sharp.

import torch
import torch.nn.functional as F
from torch import Tensor

# Scharr derivative: the direction of the gradient is nearly exact also for oblique vessels, Sobel is worse
SCHARR = torch.tensor([[-3.0, 0, 3], [-10, 0, 10], [-3, 0, 3]]) / 32


def gradient(u: Tensor) -> tuple[Tensor, Tensor]:
    """x and y derivative of every channel of u [B, C, H, W]."""
    kernels = torch.stack([SCHARR, SCHARR.T]).to(u)[:, None]
    b, c, h, w = u.shape
    d = F.conv2d(F.pad(u.reshape(b * c, 1, h, w), (1, 1, 1, 1), mode="replicate"), kernels)
    return d[:, 0].reshape(b, c, h, w), d[:, 1].reshape(b, c, h, w)


def gaussian(u: Tensor, sigma: float) -> Tensor:
    """Gaussian blur of u [B, 1, H, W]."""
    if sigma <= 0:
        return u
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1).to(u) ** 2 / (2 * sigma**2))
    k = k / k.sum()
    u = F.conv2d(F.pad(u, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(u, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def diffusion_tensor(guide: Tensor, sigma: float, rho: float, across: float) -> tuple[Tensor, Tensor, Tensor]:
    """D = [[a, b], [b, c]] in every pixel from the structure tensor of `guide` [B, 1, H, W], where the vessels are
    visible. Conductivity along the vessel = coherence (1 in a straight vessel, 0 where there is no single direction,
    e.g. at crossings, so artery and vein do not mix there), across it = `across`."""
    gx, gy = gradient(gaussian(guide, sigma))
    jxx, jxy, jyy = gaussian(gx * gx, rho), gaussian(gx * gy, rho), gaussian(gy * gy, rho)
    difference = torch.sqrt((jxx - jyy) ** 2 + 4 * jxy**2)  # of the eigenvalues
    coherence = (difference / (jxx + jyy + 1e-6)) ** 2
    # projection on the direction of the gradient (across the vessel): n n^T = (I + R) / 2
    cos2, sin2 = (jxx - jyy) / (difference + 1e-12), 2 * jxy / (difference + 1e-12)
    along = across + (1 - across) * coherence
    mean, half = (along + across) / 2, (along - across) / 2
    return mean - half * cos2, -half * sin2, mean + half * cos2


@torch.no_grad()
def diffuse(prob: Tensor, guide: Tensor | None = None, time: float = 20, sigma: float = 1.0, rho: float = 3.0,
            across: float = 0.001, step: float = 0.2, source: bool = False) -> Tensor:
    """prob [B, 3, H, W] after softmax -> the same shape after the diffusion, the channels still sum to 1.
    Heat spreads to a distance of about sqrt(2 * time) pixels along the vessel. `guide` [B, 1, H, W] gives the
    directions of the vessels, by default it is the probability of a vessel (artery + vein).
    `source`: every pixel keeps at least its original probability of a vessel, so heat is only added. Without it a thin
    vessel loses its heat to its surroundings along the vessel and disappears."""
    if guide is None:
        guide = 1 - prob[:, :1]
    a, b, c = diffusion_tensor(guide, sigma, rho, across)
    u = prob.clone()
    for _ in range(round(time / step)):
        ux, uy = gradient(u)
        u = u + step * (gradient(a * ux + b * uy)[0] + gradient(b * ux + c * uy)[1])
        if source:
            classes = u[:, 1:].clamp(min=1e-6)  # tiny negative values of the scheme would be amplified by the division
            vessel = classes.sum(dim=1, keepdim=True)
            target = torch.maximum(vessel, 1 - prob[:, :1]).clamp(max=1)
            u = torch.cat([1 - target, classes * target / vessel], dim=1)
    u = u.clamp(min=0)
    return u / u.sum(dim=1, keepdim=True)
