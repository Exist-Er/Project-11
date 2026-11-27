"""Directional change model and image preprocessing for the Phase II baseline."""

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


MODEL_VERSION = "shared-resnet18-signed-difference-v2"
DIRECTION_NAMES = ("new_construction", "demolition")


def image_tensor(image, size):
    pixels = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div_(127.5).sub_(1)


def resize_logits(logits, shape):
    return F.interpolate(logits, size=shape, mode="bilinear", align_corners=False)


def decode_masks(logits, shape, threshold):
    """Resize scores to the source grid before thresholding each direction."""
    directional = resize_logits(logits, shape).sigmoid() >= threshold
    return directional, directional.any(dim=1)


def conv_block(inputs, outputs, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size, padding=kernel_size // 2, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
    )


class DirectionalResNet(nn.Module):
    """Predict both directions with a shared encoder and order-aware decoder."""

    def __init__(self):
        super().__init__()
        encoder = resnet18(weights=None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.stages = nn.ModuleList((
            nn.Sequential(encoder.maxpool, encoder.layer1),
            encoder.layer2, encoder.layer3, encoder.layer4,
        ))
        self.projections = nn.ModuleList([
            conv_block(2 * channels, 32, 1) for channels in (64, 64, 128, 256, 512)
        ])
        self.refine = nn.ModuleList([conv_block(64, 32) for _ in range(4)])
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, before, after):
        if before.shape != after.shape:
            raise ValueError("Before and after tensors must share a grid")
        features = self.stem(torch.cat((before, after), dim=0))
        scales = [features]
        for stage in self.stages:
            features = stage(features)
            scales.append(features)

        laterals = []
        for features, project in zip(scales, self.projections):
            earlier, later = features.chunk(2)
            delta = later - earlier
            # The second half follows the same decoder with time reversed.
            signed = torch.cat((delta, -delta), dim=0)
            laterals.append(project(torch.cat((signed, signed.abs()), dim=1)))

        decoded = laterals[-1]
        for skip, refine in zip(reversed(laterals[:-1]), self.refine):
            decoded = refine(torch.cat((resize_logits(decoded, skip.shape[-2:]), skip), dim=1))
        new, demolition = self.output(decoded).chunk(2)
        return resize_logits(torch.cat((new, demolition), dim=1), before.shape[-2:])


def segmentation_loss(logits, targets):
    probabilities = logits.sigmoid()
    intersection = (probabilities * targets).sum(dim=(-2, -1))
    areas = (probabilities + targets).sum(dim=(-2, -1))
    dice = (2 * intersection + 1) / (areas + 1)
    return F.binary_cross_entropy_with_logits(logits, targets) + (1 - dice).mean()
