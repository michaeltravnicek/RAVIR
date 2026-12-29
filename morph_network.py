# Description:
# Deep morphological network: a U-Net in which every spatial operation is a dilation or an erosion with a learned
# structuring element instead of a convolution (idea: Franchi et al., "Deep morphological networks", Pattern Recognition
# 2020). 1x1 convolutions only mix the channels. Learned from scratch, there are no pretrained weights for it.
#   dilation (x + w)(p) = max over q of x(p - q) + w(q),   erosion = the same with min and - w(q)
# Its comparison is the same network with ordinary 5x5 depthwise convolutions and the same number of parameters.
#
# Usage:
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/9_morph_unet --set encoder=morph_unet learning_rate=1e-3
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/9_conv_unet --set encoder=conv_unet learning_rate=1e-3

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable


def _forward(x: Tensor, w: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Dilation and, for every pixel, which of the k * k positions of the element was the maximum."""
    h, width = x.shape[-2:]
    x = F.pad(x, [k // 2] * 4, value=-1e4)  # outside the image is never the maximum
    best = x[..., :h, :width] + w[:, 0, 0, None, None]
    index = torch.zeros_like(best, dtype=torch.uint8)
    for i in range(1, k * k):
        dy, dx = divmod(i, k)
        shifted = x[..., dy:dy + h, dx:dx + width] + w[:, dy, dx, None, None]
        index = torch.where(shifted > best, i, index)
        best = torch.maximum(best, shifted)
    return best, index.to(torch.uint8)


def _backward(grad: Tensor, index: Tensor, k: int) -> Tensor:
    """Gradient of x: every output pixel sends its gradient to the pixel which was its maximum."""
    h, width = grad.shape[-2:]
    grad, index = F.pad(grad, [k // 2] * 4), F.pad(index, [k // 2] * 4, value=255)
    total = torch.zeros_like(grad[..., :h, :width])
    for i in range(k * k):
        dy, dx = k - 1 - i // k, k - 1 - i % k
        part = (..., slice(dy, dy + h), slice(dx, dx + width))
        total = total + torch.where(index[part] == i, grad[part], 0.0)
    return total


# The compiler joins the loops into one operation on the GPU, 40x faster. It compiles every size of x separately (about a
# minute at the beginning), one version for all sizes (dynamic=True) was as slow as without the compiler.
torch._dynamo.config.cache_size_limit = 64
_compiled = {f: torch.compile(f, dynamic=False) for f in (_forward, _backward)}


class _Dilation(Function):
    """Autograd would keep all k * k shifted copies of x. The gradient only needs to know which one was the maximum,
    one byte per pixel, so the network fits into the memory also in the full resolution."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor) -> Tensor:
        best, index = (_compiled[_forward] if x.is_cuda else _forward)(x, w, w.shape[-1])
        ctx.save_for_backward(index)
        ctx.k = w.shape[-1]
        return best

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        (index,), k = ctx.saved_tensors, ctx.k
        n, c, h, _ = grad.shape
        rows = grad.new_zeros(n, c, h, k * k).scatter_add_(3, index.long(), grad)  # by rows, a long sum is inaccurate
        grad_x = (_compiled[_backward] if grad.is_cuda else _backward)(grad, index, k)
        return grad_x, rows.sum((0, 2)).view(c, k, k)


def parameter_groups(network: nn.Module, learning_rate: float, elements: float = 20.0) -> list[dict]:
    """Parameters for the optimizer, structuring elements with a higher learning rate. Their values are about ten times
    larger than the weights of convolutions, so with the same one they stay nearly as random as at the beginning."""
    special = [m.weight for m in network.modules() if isinstance(m, StructuringElement)]
    ids = {id(p) for p in special}
    groups = [{"params": [p for p in network.parameters() if id(p) not in ids], "lr": learning_rate}]
    return groups + ([{"params": special, "lr": learning_rate * elements, "weight_decay": 0.0}] if special else [])


class StructuringElement(nn.Module):
    """One learned k x k structuring element for every channel. It starts as a paraboloid, sharp in some channels (they
    change the image little) and flat in others (they behave as max pooling)."""

    def __init__(self, channels: int, k: int = 5):
        super().__init__()
        axis = torch.arange(k) - k // 2
        distance = (axis[:, None] ** 2 + axis[None] ** 2).float()
        self.weight = nn.Parameter(-distance * torch.rand(channels, 1, 1) * 0.5)

    def dilate(self, x: Tensor) -> Tensor:
        return _Dilation.apply(x, self.weight)

    def erode(self, x: Tensor) -> Tensor:
        return -_Dilation.apply(-x, self.weight.flip(1, 2))


class MorphologicalBlock(nn.Module):
    """Dilation, erosion and both top-hats (closing - x keeps thin dark structures, x - opening the bright ones), mixed
    by a 1x1 convolution. Maximum and minimum are already nonlinear, so there is no ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        c = out_channels // 2
        self.reduce = nn.Sequential(nn.Conv2d(in_channels, c, 1, bias=False), nn.BatchNorm2d(c))
        self.first, self.second = StructuringElement(c), StructuringElement(c)
        self.mix = nn.Sequential(nn.Conv2d(5 * c, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(x)
        dilated, eroded = self.first.dilate(x), self.second.erode(x)
        closing, opening = self.first.erode(dilated), self.second.dilate(eroded)
        return self.mix(torch.cat([x, dilated, eroded, closing - x, x - opening], dim=1))


class ConvolutionalBlock(nn.Module):
    """The comparison: depthwise convolutions with ReLU at the places of the morphological operations."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        c = out_channels // 2
        self.reduce = nn.Sequential(nn.Conv2d(in_channels, c, 1, bias=False), nn.BatchNorm2d(c))
        self.first, self.second = (nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False) for _ in range(2))
        self.mix = nn.Sequential(nn.Conv2d(5 * c, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(x)
        a, b = F.relu(self.first(x)), F.relu(self.second(x))
        return self.mix(torch.cat([x, a, b, F.relu(self.first(a)), F.relu(self.second(b))], dim=1))


class ChoiceBlock(nn.Module):
    """Erosion, dilation and convolution of every channel and a choice between them in every pixel (softmax of two small
    depthwise convolutions), tested first on simple pictures in morph_inception/. With morphological=False all three
    branches are convolutions, the comparison which has the same choice but no morphology."""

    def __init__(self, in_channels: int, out_channels: int, morphological: bool = True, k: int = 5):
        super().__init__()
        c = out_channels // 2
        self.reduce = nn.Sequential(nn.Conv2d(in_channels, c, 1, bias=False), nn.BatchNorm2d(c))
        self.morphological = morphological
        if morphological:
            self.erosion, self.dilation = StructuringElement(c, k), StructuringElement(c, k)
            for element in (self.erosion, self.dilation):  # nearly a full square, see morph_inception/network.py
                nn.init.uniform_(element.weight, -0.05, 0)
        self.convolution = nn.Conv2d(c, c if morphological else 3 * c, k, padding=k // 2, groups=c, bias=False)
        self.choice = nn.Sequential(nn.BatchNorm2d(3 * c, affine=False), nn.Conv2d(3 * c, 4 * c, k, padding=k // 2, groups=c),
                                    nn.ReLU(), nn.Conv2d(4 * c, 3 * c, k, padding=k // 2, groups=c))
        self.mix = nn.Sequential(nn.Conv2d(c, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(x)
        n, c, h, w = x.shape
        convolved = self.convolution(x).view(n, c, -1, h, w)
        if self.morphological:
            branches = torch.cat([self.erosion.erode(x)[:, :, None], self.dilation.dilate(x)[:, :, None], convolved], dim=2)
        else:
            branches = convolved  # [N, channel, 3 branches, H, W]
        weights = self.choice(branches.flatten(1, 2)).view_as(branches).softmax(2)
        self.weights = weights.detach()  # for pictures of the choice
        return self.mix((branches * weights).sum(2))


class MorphUNet(nn.Module):
    """Same input and output as DResUnet: [B, 3, H, W] (three times the same gray image) -> logits [B, 3, H, W]."""

    def __init__(self, morphological: bool = True, widths: tuple[int, ...] = (32, 64, 128, 256, 256),
                 in_channels: int = 1, out_channels: int = 3):
        super().__init__()
        block = MorphologicalBlock if morphological else ConvolutionalBlock

        def level(a: int, b: int) -> nn.Module:
            return nn.Sequential(block(a, b), block(b, b))

        self.in_channels = in_channels
        self.down = nn.ModuleList(level(a, b) for a, b in zip((in_channels, *widths), widths))
        self.up = nn.ModuleList(level(a + b, a) for a, b in zip(widths, widths[1:]))
        self.head = nn.Conv2d(widths[0], out_channels, 1)

    def freeze_encoder(self, frozen: bool) -> None:
        if frozen:
            raise SystemExit("this network has no pretrained encoder, use freeze_epochs=0")

    def forward(self, x: Tensor) -> Tensor:
        x, skips = x[:, :self.in_channels], []
        for i, down in enumerate(self.down):
            x = down(F.max_pool2d(x, 2) if i else x)  # maximum = dilation by a flat 2x2 element
            skips.append(x)
        for skip, up in zip(skips[-2::-1], reversed(self.up)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = up(torch.cat([skip, x], dim=1))
        return self.head(x)
