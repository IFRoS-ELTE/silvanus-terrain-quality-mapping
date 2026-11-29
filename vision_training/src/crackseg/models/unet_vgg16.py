"""Checkpoint-compatible binary U-Net VGG16 from khanhha/crack_segmentation.

Architecture/state-dict names follow UNet16 at upstream commit
e924b6a3632134848b993c68e7295b1aae92ce28 (bilinear decoder, 32 filters):
https://github.com/khanhha/crack_segmentation/blob/e924b6a3632134848b993c68e7295b1aae92ce28/unet/unet_transfer.py

The full crack checkpoint supplies both encoder and decoder weights. Building
this model never downloads a second set of ImageNet weights or requires CUDA.
"""

import torch
from torch import nn
from torchvision.models import vgg16


class ConvRelu(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.conv(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvRelu(in_channels, middle_channels),
            ConvRelu(middle_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class UNetVGG16(nn.Module):
    depth = 5  # input is padded to a multiple of 32 by the common inference code

    def __init__(self, freeze_encoder=False):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.encoder = vgg16(weights=None).features
        self.relu = nn.ReLU(inplace=True)
        # The encoder and conv1..5 intentionally share modules: the released
        # checkpoint includes both names for the same encoder tensors.
        self.conv1 = nn.Sequential(self.encoder[0], self.relu, self.encoder[2], self.relu)
        self.conv2 = nn.Sequential(self.encoder[5], self.relu, self.encoder[7], self.relu)
        self.conv3 = nn.Sequential(self.encoder[10], self.relu, self.encoder[12], self.relu,
                                   self.encoder[14], self.relu)
        self.conv4 = nn.Sequential(self.encoder[17], self.relu, self.encoder[19], self.relu,
                                   self.encoder[21], self.relu)
        self.conv5 = nn.Sequential(self.encoder[24], self.relu, self.encoder[26], self.relu,
                                   self.encoder[28], self.relu)
        self.center = DecoderBlock(512, 512, 256)
        self.dec5 = DecoderBlock(768, 512, 256)
        self.dec4 = DecoderBlock(768, 512, 256)
        self.dec3 = DecoderBlock(512, 256, 64)
        self.dec2 = DecoderBlock(192, 128, 32)
        self.dec1 = ConvRelu(96, 32)
        self.final = nn.Conv2d(32, 1, 1)
        if freeze_encoder:
            self.encoder.requires_grad_(False)

    def forward(self, x):
        c1 = self.conv1(x)
        c2 = self.conv2(self.pool(c1))
        c3 = self.conv3(self.pool(c2))
        c4 = self.conv4(self.pool(c3))
        c5 = self.conv5(self.pool(c4))
        center = self.center(self.pool(c5))
        d5 = self.dec5(torch.cat([center, c5], 1))
        d4 = self.dec4(torch.cat([d5, c4], 1))
        d3 = self.dec3(torch.cat([d4, c3], 1))
        d2 = self.dec2(torch.cat([d3, c2], 1))
        return self.final(self.dec1(torch.cat([d2, c1], 1)))
