"""CNN com pré-treino por imagem mascarada (estilo SimMIM) para rasters LiDAR + RGB.

Blocos de ``mask_patch``×``mask_patch`` pixels são escondidos; o codificador (ResNet pequena)
vê a imagem com buracos e um canal indicando a máscara; um decodificador leve reconstrói
os pixels escondidos. A perda é L1 só nas regiões mascaradas. Depois do pré-treino,
o codificador gera um vetor de 256 dimensões por recorte (média global da última camada).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.skip(x))


class Encoder(nn.Module):
    """ResNet compacta: 64×64 → 8×8×256 (redução de 8×)."""

    def __init__(self, in_ch: int, widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock(c, w, stride), BasicBlock(w, w, 1)]
            c = w
        self.layers = nn.Sequential(*layers)
        self.out_dim = c
        self.reduction = 2 ** (len(widths) - 1)

    def forward(self, x):
        return self.layers(self.stem(x))

    def embed(self, x):
        return self.forward(x).mean(dim=(2, 3))


def random_mask(b: int, h: int, w: int, patch: int, ratio: float, device=None) -> torch.Tensor:
    gh, gw = h // patch, w // patch
    n_mask = int(round(ratio * gh * gw))
    scores = torch.rand(b, gh * gw, device=device)
    idx = scores.argsort(dim=1)[:, :n_mask]
    m = torch.zeros(b, gh * gw, device=device)
    m.scatter_(1, idx, 1.0)
    m = m.view(b, 1, gh, gw)
    return F.interpolate(m, scale_factor=patch, mode="nearest")  # [B,1,H,W], 1 = escondido


class MaskedAutoencoder(nn.Module):
    def __init__(self, in_ch: int, mask_patch: int = 8, mask_ratio: float = 0.6):
        super().__init__()
        self.in_ch, self.mask_patch, self.mask_ratio = in_ch, mask_patch, mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1, in_ch, 1, 1))
        self.encoder = Encoder(in_ch + 1)
        r = self.encoder.reduction
        self.decoder = nn.Sequential(nn.Conv2d(self.encoder.out_dim, in_ch * r * r, 1), nn.PixelShuffle(r))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        b, _, h, w = x.shape
        if mask is None:
            mask = random_mask(b, h, w, self.mask_patch, self.mask_ratio, x.device)
        xm = x * (1 - mask) + self.mask_token * mask
        rec = self.decoder(self.encoder(torch.cat([xm, mask], 1)))
        loss = ((rec - x).abs() * mask).sum() / (mask.sum() * self.in_ch + 1e-6)
        return loss, rec, mask

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros(x.shape[0], 1, *x.shape[2:], device=x.device, dtype=x.dtype)
        return self.encoder.embed(torch.cat([x, zeros], 1))
