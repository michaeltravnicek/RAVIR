# STUDENT's UCO: 535360

# Description:
# This file should contain network class. The class should subclass the torch.nn.Module class.


import torch
from torch import nn

import torchvision


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )


def up_conv(in_channels, out_channels):
    """2x upsampling: smooth bilinear interpolation + 3x3 conv (no 2x2 grid pattern, unlike ConvTranspose2d)."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
    )


class DResUnet(nn.Module):
    """Deep Unet with a ResNet encoder (resnet18/34/50/101/152). Most of the class was taken from github repository
    already created and I only modified it to fit my needs.

    Full-resolution skip (block0): the first encoder block (conv 7x7, stride 2) already halves the resolution,
    so the deepest decoder level would only see half-resolution features and up_conv10 would have to guess
    the fine detail. block0 extracts 32 feature maps from the input image at the full resolution, they are
    concatenated with the upsampled decoder output and processed by a double_conv before the final 1x1 conv,
    as in the original U-Net. This matters for thin vessels that are only 1-3 px wide.
    """

    def __init__(self, encoder=torchvision.models.resnet34, *, pretrained=True, out_channels=2):
        super().__init__()
        self.encoder = encoder(weights='DEFAULT' if pretrained else None)  # DEFAULT = trained on ImageNet
        layers = list(self.encoder.children())

        self.block1 = nn.Sequential(*layers[:3])
        self.block2 = nn.Sequential(*layers[3:5])
        self.block3 = layers[5]
        self.block4 = layers[6]
        self.block5 = layers[7]

        # channels of block2..block5: resnet18/34 (basic blocks) 64, 128, 256, 512; resnet50+ (bottleneck) 4x more
        e = self.encoder.fc.in_features // 512
        c2, c3, c4, c5 = 64 * e, 128 * e, 256 * e, 512 * e

        self.up_conv6 = up_conv(c5, 512)
        self.conv6 = double_conv(512 + c4, 512)
        self.up_conv7 = up_conv(512, 256)
        self.conv7 = double_conv(256 + c3, 256)
        self.up_conv8 = up_conv(256, 128)
        self.conv8 = double_conv(128 + c2, 128)
        self.up_conv9 = up_conv(128, 64)
        self.conv9 = double_conv(64 + 64, 64)
        self.up_conv10 = up_conv(64, 32)

        self.block0 = double_conv(3, 32)  # full-resolution features straight from the input image
        self.conv10 = nn.Sequential(double_conv(32 + 32, 32), nn.Conv2d(32, out_channels, kernel_size=1))
        self.encoder_frozen = False

    def freeze_encoder(self, frozen: bool) -> None:
        """Frozen = the pretrained encoder does not learn, only the decoder does."""
        self.encoder_frozen = frozen
        self.encoder.requires_grad_(not frozen)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()  # otherwise its batch normalisation would still update the pretrained statistics
        return self

    def forward(self, x):
        image = x
        block1 = self.block1(x)
        block2 = self.block2(block1)
        block3 = self.block3(block2)
        block4 = self.block4(block3)
        block5 = self.block5(block4)

        x = self.up_conv6(block5)
        x = torch.cat([x, block4], dim=1)
        x = self.conv6(x)

        x = self.up_conv7(x)
        x = torch.cat([x, block3], dim=1)
        x = self.conv7(x)

        x = self.up_conv8(x)
        x = torch.cat([x, block2], dim=1)
        x = self.conv8(x)

        x = self.up_conv9(x)
        x = torch.cat([x, block1], dim=1)
        x = self.conv9(x)

        x = self.up_conv10(x)
        x = torch.cat([x, self.block0(image)], dim=1)  # full-resolution skip
        x = self.conv10(x)

        return x
