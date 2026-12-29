# Description:
# Network from SLOctolyzer (Burke et al. 2024, https://github.com/jaburke166/SLOctolyzer, licence GPL-3.0), prepared for
# fine-tuning on RAVIR. It is a U-Net with a ResNet101 encoder which was trained to find arteries, veins and the optic
# disc in infrared retinal images 768 x 768. Its authors did not train this network on RAVIR, they only tested it there
# (Table 2 of https://arxiv.org/abs/2406.16466), so the cross-validation on RAVIR is fair.
#
# Usage:
#   python slo_network.py       # downloads the weights (200 MB) to pretrained/, they are not in git
#   python cv.py "RAVIR Dataset/train_cv" --out cv_runs/6_sloctolyzer \
#       --set encoder=sloctolyzer image_size=768 batch_size=1 accumulation_steps=2 learning_rate=5e-5

import importlib
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from torch import Tensor, nn
from torch.serialization import get_unsafe_globals_in_checkpoint, safe_globals

URL = "https://github.com/jaburke166/SLOctolyzer/releases/download/v1.0/avosegmenter_weights.pth"
SHA256 = "af434736f3178cc960501c8c4f165dafaeee8c2736355d5e2c0f4fb32d19c1e4"
WEIGHTS = Path(__file__).parent / "pretrained" / "sloctolyzer_avo.pt"
ARTERY, VEIN = 1, 2  # outputs of the original network: vessel, artery, vein, optic disc
RENAMED = {"DecoderBlock": "UnetDecoderBlock"}  # class of segmentation_models_pytorch with a new name


def download_weights() -> None:
    """Downloads the original file and saves only its weights. The file contains the whole network as Python objects,
    so only classes of the known libraries are allowed in it."""
    WEIGHTS.parent.mkdir(exist_ok=True)
    original = WEIGHTS.with_suffix(".download")
    torch.hub.download_url_to_file(URL, str(original), hash_prefix=SHA256)
    allowed = []
    for name in get_unsafe_globals_in_checkpoint(original):
        module, _, cls = name.rpartition(".")
        if module.split(".")[0] not in ("torch", "torchvision", "segmentation_models_pytorch"):
            raise SystemExit(f"unexpected class {name} in {URL}")
        module = importlib.import_module(module)
        allowed.append((getattr(module, cls if hasattr(module, cls) else RENAMED[cls]), name))
    with safe_globals(allowed):
        network = torch.load(original, map_location="cpu", weights_only=True)
    torch.save(network.state_dict(), WEIGHTS)
    original.unlink()
    print(f"saved {WEIGHTS}")


class SLOUnet(nn.Module):
    """Same input and output as DResUnet: image normalised as for ImageNet [B, 3, H, W] -> logits of background, artery
    and vein [B, 3, H, W], so the training, evaluation and inference need no changes."""

    def __init__(self, *, pretrained: bool = True):
        super().__init__()
        self.net = smp.Unet("resnet101", encoder_weights=None, in_channels=1, classes=4)
        if pretrained:
            if not WEIGHTS.exists():
                raise SystemExit("the weights of SLOctolyzer are missing, first run: python slo_network.py")
            self.net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        # The original outputs are independent (sigmoid), ours compete (softmax). With the logit of the background 0,
        # softmax gives the same probability as sigmoid wherever only one of artery and vein is likely, so the network
        # starts with everything it has learned.
        old, new = self.net.segmentation_head[0], nn.Conv2d(16, 3, kernel_size=3, padding=1)
        with torch.no_grad():
            for parameter, original in ((new.weight, old.weight), (new.bias, old.bias)):
                parameter[0] = 0
                parameter[1:] = original[[ARTERY, VEIN]]
        self.net.segmentation_head[0] = new
        self.encoder_frozen = False

    def freeze_encoder(self, frozen: bool) -> None:
        self.encoder_frozen = frozen
        self.net.encoder.requires_grad_(not frozen)

    def train(self, mode: bool = True):
        """Batch normalisation keeps the pretrained statistics: a batch is only one image, too few for new ones."""
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        gray = x[:, :1] * 0.229 + 0.485  # back from the ImageNet normalisation, see TO_INPUT in training.py
        return self.net((gray - 0.5) / 0.5)


if __name__ == "__main__":
    download_weights()
