# Line-shaped structuring elements in 8 directions for the first level of MorphUNet (512 px, on the way down and up), and the
# comparison: the same lines as kernels of convolutions, the same number of parameters. All other levels stay as they were.
#   python lines.py      checks (values against a direct calculation, gradients, closing >= x >= opening, parameters)
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import morph_network as m  # noqa: E402

LENGTH, DIRECTIONS = 15, 8
Round, RoundUNet = m.StructuringElement, m.MorphUNet


def offsets(length: int = LENGTH, directions: int = DIRECTIONS) -> tuple:
    """(dy, dx) of the points of every line, one point in every row or column, symmetric around the middle."""
    out = []
    for d in range(directions):
        s, c = math.sin(math.pi * d / directions), math.cos(math.pi * d / directions)
        steps = range(-(length // 2), length // 2 + 1)
        flat = abs(c) >= abs(s) - 1e-9
        out.append(tuple((round(t * s / c), t) if flat else (t, round(t * c / s)) for t in steps))
    return tuple(out)


def _shift(x: Tensor, points: tuple, r: int, h: int, w: int) -> Tensor:
    """Channels are in groups by the direction, every group is moved by its own point. x is already padded by r."""
    g = x.shape[1] // len(points)
    return torch.cat([x[:, d * g:(d + 1) * g, r + dy:r + dy + h, r + dx:r + dx + w] for d, (dy, dx) in enumerate(points)], 1)


def _forward(x: Tensor, w: Tensor, line: tuple) -> tuple[Tensor, Tensor]:
    """The channels of one direction, x already padded by r = length // 2."""
    r = len(line) // 2
    h, width = x.shape[-2] - 2 * r, x.shape[-1] - 2 * r
    best = x[..., r + line[0][0]:r + line[0][0] + h, r + line[0][1]:r + line[0][1] + width] + w[:, 0, None, None]
    index = torch.zeros_like(best, dtype=torch.uint8)
    for i, (dy, dx) in enumerate(line[1:], 1):
        shifted = x[..., r + dy:r + dy + h, r + dx:r + dx + width] + w[:, i, None, None]
        index = torch.where(shifted > best, i, index)
        best = torch.maximum(best, shifted)
    return best, index.to(torch.uint8)


def _backward(grad: Tensor, index: Tensor, line: tuple) -> Tensor:
    r = len(line) // 2
    h, width = grad.shape[-2] - 2 * r, grad.shape[-1] - 2 * r
    total = torch.zeros_like(grad[..., :h, :width])
    for i, (dy, dx) in enumerate(line):
        part = (..., slice(r - dy, r - dy + h), slice(r - dx, r - dx + width))
        total = total + torch.where(index[part] == i, grad[part], 0.0)
    return total


# One direction after another: a compiled loop over all of them at once was 6x slower than the round elements.
_compiled = {f: torch.compile(f, dynamic=False) for f in (_forward, _backward)}


class _LineDilation(Function):
    """As _Dilation in morph_network.py: only the index of the maximum is kept."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, lines: tuple) -> Tensor:
        f, r = _compiled[_forward] if x.is_cuda else _forward, len(lines[0]) // 2
        groups = zip(F.pad(x, [r] * 4, value=-1e4).chunk(len(lines), 1), w.chunk(len(lines)), lines)
        best, index = (torch.cat(z, 1) for z in zip(*(f(a, b, line) for a, b, line in groups)))
        ctx.save_for_backward(index)
        ctx.lines = lines
        return best

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor):
        (index,), n = ctx.saved_tensors, len(ctx.lines[0])
        b, c, h, _ = grad.shape
        rows = grad.new_zeros(b, c, h, n).scatter_add_(3, index.long(), grad)
        f, r = _compiled[_backward] if grad.is_cuda else _backward, n // 2
        groups = zip(F.pad(grad, [r] * 4).chunk(len(ctx.lines), 1), F.pad(index, [r] * 4, value=255).chunk(len(ctx.lines), 1), ctx.lines)
        return torch.cat([f(a, b, line) for a, b, line in groups], 1), rows.sum((0, 2)), None


class LineElement(Round):
    """One learned line for every channel. Starts as a parabola with the same depth at the ends as the 5 x 5 paraboloid has at its
    edge (0 to -2). It is a StructuringElement, so parameter_groups() gives it the same higher learning rate."""

    def __init__(self, channels: int):
        nn.Module.__init__(self)
        assert channels % DIRECTIONS == 0
        self.lines = offsets()
        t = (torch.arange(LENGTH) - LENGTH // 2).float() / (LENGTH // 2)
        self.weight = nn.Parameter(-t ** 2 * torch.rand(channels, 1) * 2)

    def dilate(self, x: Tensor) -> Tensor:
        return _LineDilation.apply(x, self.weight, self.lines)

    def erode(self, x: Tensor) -> Tensor:
        return -_LineDilation.apply(-x, self.weight.flip(1), self.lines)


class LineConvolution(nn.Module):
    """Depthwise convolution with a kernel which is not zero only on the line. The beginning as in nn.Conv2d."""

    def __init__(self, channels: int):
        super().__init__()
        assert channels % DIRECTIONS == 0
        r, g = LENGTH // 2, channels // DIRECTIONS
        self.weight = nn.Parameter(torch.empty(channels, LENGTH).uniform_(-LENGTH ** -0.5, LENGTH ** -0.5))
        places = torch.tensor([[(dy + r) * LENGTH + dx + r for dy, dx in l] for l in offsets() for _ in range(g)])
        self.register_buffer("places", places, persistent=False)

    def kernel(self) -> Tensor:
        flat = self.weight.new_zeros(len(self.weight), LENGTH ** 2).scatter(1, self.places, self.weight)
        return flat.view(-1, 1, LENGTH, LENGTH)

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, self.kernel(), padding=LENGTH // 2, groups=len(self.weight))


class LineUNet(RoundUNet):
    def __init__(self, morphological: bool = True, **how):
        super().__init__(morphological, **how)
        for level in (self.down[0], self.up[0]):
            for block in level:
                c = block.reduce[0].out_channels
                new = LineElement if morphological else LineConvolution
                block.first, block.second = new(c), new(c)


def check() -> None:
    torch.manual_seed(0)
    lines = offsets()
    for l in lines:
        assert len(set(l)) == LENGTH and all((-a, -b) in l for a, b in l) and max(abs(v) for p in l for v in p) == LENGTH // 2
    for device in ("cpu", "cuda"):
        x = torch.randn(2, 16, 40, 33, device=device)
        e = LineElement(16).to(device)
        with torch.no_grad():
            e.weight += torch.randn_like(e.weight) * 0.3
        w = e.weight.detach()
        padded, direct = F.pad(x, [7] * 4, value=-1e4), torch.full_like(x, -1e9)
        for c in range(16):
            for i, (dy, dx) in enumerate(lines[c // 2]):
                direct[:, c] = torch.maximum(direct[:, c], padded[:, c, 7 + dy:47 + dy, 7 + dx:40 + dx] + w[c, i])
        assert torch.equal(e.dilate(x), direct), device
        closing, opening = e.erode(e.dilate(x)), e.dilate(e.erode(x))
        inside = (..., slice(7, -7), slice(7, -7))
        assert (closing - x)[inside].min() > -1e-5 and (x - opening)[inside].min() > -1e-5, device
        # the gradient against autograd of the direct maximum
        a, b, t = x.clone().requires_grad_(), w.clone().requires_grad_(), torch.randn_like(x)
        p = F.pad(a, [7] * 4, value=-1e4)
        s = torch.stack([_shift(p, tuple(l[i] for l in lines), 7, 40, 33) + b[:, i, None, None] for i in range(LENGTH)]).amax(0)
        right = torch.autograd.grad((s * t).sum(), (a, b))
        a2 = x.clone().requires_grad_()
        mine = torch.autograd.grad((e.dilate(a2) * t).sum(), (a2, e.weight))
        assert all(torch.allclose(q, r, atol=1e-4) for q, r in zip(mine, right)), device
        k = LineConvolution(16).to(device)
        y = sum(_shift(F.pad(x, [7] * 4), tuple(l[i] for l in lines), 7, 40, 33) * k.weight[:, i, None, None] for i in range(LENGTH))
        assert torch.allclose(k(x), y, atol=1e-4), device
    counts = {n: sum(p.numel() for p in c(morphological=q).parameters()) for n, c, q in
              (("round morph", RoundUNet, True), ("round conv", RoundUNet, False), ("line morph", LineUNet, True), ("line conv", LineUNet, False))}
    assert counts["line morph"] == counts["line conv"]
    groups = m.parameter_groups(LineUNet(True), 1e-3)
    print("checks passed", counts, "elements with the higher learning rate", len(groups[1]["params"]))


if __name__ == "__main__":
    check()
