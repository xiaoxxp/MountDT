"""PMFDNet partial-channel residual block.

Derived from haiduo/PartialNet models/partialnet.py at
679cfc0d6f54872686db308de0c4068ee7caf084 (SRM, Partial_conv3, MLPBlock).
Only the channel_type='se', auto_div=False, use_spatial=False path is retained.
BN eps/momentum, unbiased std and residual topology are explicit contract terms.

Copyright (c) 2024 Huang Haiduo
Original source also carries Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import torch
from torch import nn


class SRM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cfc1 = nn.Conv2d(channels, channels, (1, 2), bias=False)
        self.bn = nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1)
        self.sigmoid = nn.Hardsigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        flattened = x.reshape(b, c, -1)
        mean = flattened.mean(-1).view(b, c, 1, 1)
        std = flattened.std(-1, unbiased=True).view(b, c, 1, 1)
        z = self.cfc1(torch.cat([mean, std], dim=-1))
        gate = self.sigmoid(self.bn(z)).reshape(b, c, 1, 1)
        return x * gate.expand_as(x)


class PartialChannelMixing(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dim_conv3 = channels // 4
        self.dim_untouched = channels - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)
        self.attn = SRM(self.dim_untouched)
        self.norm = nn.BatchNorm2d(self.dim_untouched, eps=1e-5, momentum=0.1)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        return torch.cat((self.partial_conv3(x1), self.norm(self.attn(x2))), dim=1)


class R55PartialChannelBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels not in (256, 512):
            raise ValueError('A1 is frozen to stride-1 C256/C512 blocks')
        self.spatial_mixing = PartialChannelMixing(channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1, bias=False),
            nn.BatchNorm2d(2 * channels, eps=1e-5, momentum=0.1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1, bias=False),
        )

    def forward(self, x):
        return x + self.mlp(self.spatial_mixing(x))
