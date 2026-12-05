"""Contract-C2 mock of AquaGain (the class printed in the plan, section ★), used by the Pico pipeline until
A delivers ai/aqualens/aquagain.py. Module-level so checkpoints can pickle it. Do not diverge from C2."""
import torch
from torch import nn


class AquaGain(nn.Module):
    """Per-image adaptive correction: per-channel gain/bias + local contrast."""

    def __init__(self, c=3, r=4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, c * r, 1), nn.ReLU(inplace=True), nn.Conv2d(c * r, c * 2, 1))
        self.local = nn.Conv2d(c, c, 3, padding=1, groups=c)

    def forward(self, x):
        g = self.fc(self.pool(x))
        gain, bias = g.chunk(2, dim=1)
        gain = torch.sigmoid(gain) * 2.0
        x = x * gain + bias
        return x + 0.1 * self.local(x)
