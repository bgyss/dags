"""Small spatial U-Net of the recurrent lighting stabilizer (paper §2.3, plan §4.2).

Three levels at widths 16/32/64 plus a 56-wide bottleneck. The paper gives only the parameter count
(≈0.28 M); the layout is ours. Inputs are the blurred log-illumination key, the G-buffer guides and the
warped history with its usable-history weight, so the gate can see whether history agrees with the
current frame. Outputs are the spatial estimate `L^s` (predicted as a residual on the blurred key), the
gate logit `g` and the small residual `δ`.
"""

from __future__ import annotations

import torch
from torch import nn

# blurred L (3) + albedo (3) + normal (3) + depth (1) + warped history L (3) + history weight (1)
IN_CHANNELS = 14
WIDTHS = (16, 32, 64)
PARAM_TARGET = 280_000
PARAM_TOLERANCE = 0.05  # the test asserts the count is within 5 % of the paper's ≈0.28 M
DELTA_SCALE = 0.1


def _block(cin: int, cout: int) -> nn.Sequential:
    groups = max(1, cout // 8)
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(groups, cout),
        nn.SiLU(),
    )


class StabilizerUNet(nn.Module):
    def __init__(self, in_channels: int = IN_CHANNELS, widths: tuple[int, int, int] = WIDTHS, mid: int = 56):
        super().__init__()
        w1, w2, w3 = widths
        self.enc1 = _block(in_channels, w1)
        self.enc2 = _block(w1, w2)
        self.enc3 = _block(w2, w3)
        self.mid = _block(w3, mid)
        self.up3 = nn.Conv2d(mid, w3, 1)
        self.dec3 = _block(2 * w3, w3)
        self.up2 = nn.Conv2d(w3, w2, 1)
        self.dec2 = _block(2 * w2, w2)
        self.up1 = nn.Conv2d(w2, w1, 1)
        self.dec1 = _block(2 * w1, w1)
        self.head = nn.Conv2d(w1, 3 + 1 + 3, 1)
        self.pool = nn.AvgPool2d(2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return nn.functional.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (N, IN_CHANNELS, H, W), channel 0..2 the blurred key. Returns (L^s, gate logit, δ)."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.dec3(torch.cat([self._up(self.up3(m), e3), e3], 1))
        d2 = self.dec2(torch.cat([self._up(self.up2(d3), e2), e2], 1))
        d1 = self.dec1(torch.cat([self._up(self.up1(d2), e1), e1], 1))
        out = self.head(d1)
        l_s = x[:, :3] + out[:, :3]
        gate_logit = out[:, 3:4]
        delta = DELTA_SCALE * torch.tanh(out[:, 4:7])
        return l_s, gate_logit, delta


def param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
