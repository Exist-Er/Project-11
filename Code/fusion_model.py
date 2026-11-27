"""Small residual encoder/decoder for frozen ChangeFormer and RF-DETR evidence."""
import torch
from torch import nn
from torch.nn import functional as F


CHANNELS = ('before_r', 'before_g', 'before_b', 'after_r', 'after_g', 'after_b',
            'construction_probability', 'demolition_probability',
            'before_building_confidence', 'after_building_confidence')
MODEL_VERSION = 'residual-fusion-v1'


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.GroupNorm(4, channels), nn.SiLU(),
                                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.GroupNorm(4, channels))

    def forward(self, inputs):
        return F.silu(inputs + self.layers(inputs))


class ResidualFusionNet(nn.Module):
    """Predict bounded logit corrections; initialize to the frozen baseline."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(10, 16, 3, padding=1), nn.SiLU(), ResidualBlock(16))
        self.down1 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(), ResidualBlock(32))
        self.down2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(), ResidualBlock(64))
        self.up1 = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.SiLU(), ResidualBlock(32))
        self.up2 = nn.Sequential(nn.Conv2d(48, 16, 3, padding=1), nn.SiLU(), ResidualBlock(16))
        self.output = nn.Conv2d(16, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != len(CHANNELS):
            raise ValueError('Fusion expects B x 10 x H x W inputs')
        first = self.stem(inputs)
        second = self.down1(first)
        deep = self.down2(second)
        up = self.up1(torch.cat((F.interpolate(deep, size=second.shape[-2:], mode='bilinear', align_corners=False), second), 1))
        up = self.up2(torch.cat((F.interpolate(up, size=first.shape[-2:], mode='bilinear', align_corners=False), first), 1))
        base = torch.logit(inputs[:, 6:8].clamp(1e-4, 1 - 1e-4))
        return base + 2 * torch.tanh(self.output(up))


def fusion_loss(logits, target, positive_weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
    probabilities = logits.sigmoid()
    intersection = (probabilities * target).sum((0, 2, 3))
    dice = (2 * intersection + 1) / (probabilities.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)
    return bce + (1 - dice).mean()
