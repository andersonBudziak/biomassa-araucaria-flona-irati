"""Embeddings de modelo de fundação para os recortes Sentinel-2 de cada parcela.

Modelo padrão: ResNet-50 pré-treinada de forma autossupervisionada (MoCo) no SSL4EO-S12,
via ``torchgeo`` (``ResNet50_Weights.SENTINEL2_ALL_MOCO``, 13 bandas L1C).
Nossos dados são L2A, sem as bandas B01, B09 e B10: elas entram como zero, e a reflectância é
usada na mesma escala (DN/10000). É uma aproximação documentada; para comparar, use também
``--modelo prithvi`` (Prithvi-EO-2.0, 6 bandas HLS) se tiver o ``terratorch`` instalado.

    python -m flona.s2.embeddings --chips C:/dev/flona_resultados/s2/chips_s2_anuais.npz \
        --ano 2025 --out C:/dev/flona_resultados/s2/embeddings_s2.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SSL4EO_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
PRITHVI_ORDER = ["B02", "B03", "B04", "B8A", "B11", "B12"]


def reorder(chips: np.ndarray, bands: list[str], order: list[str]) -> np.ndarray:
    """chips [N, C, H, W] → [N, len(order), H, W], com zero nas bandas ausentes."""
    out = np.zeros((chips.shape[0], len(order), *chips.shape[2:]), dtype="float32")
    for i, b in enumerate(order):
        if b in bands:
            out[:, i] = chips[:, bands.index(b)]
    return np.nan_to_num(out)


def backbone(name: str = "ssl4eo", pretrained: bool = True):
    if name == "ssl4eo":
        from torchgeo.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO if pretrained else None, num_classes=0, in_chans=13)
        return m.eval(), SSL4EO_ORDER
    if name == "prithvi":
        from terratorch.registry import BACKBONE_REGISTRY

        m = BACKBONE_REGISTRY.build("prithvi_eo_v2_300", pretrained=pretrained, num_frames=1)
        return m.eval(), PRITHVI_ORDER
    raise ValueError(name)


@torch.no_grad()
def embed(model, x: np.ndarray, batch: int = 32, size: int | None = None, device="cpu") -> np.ndarray:
    model = model.to(device)
    outs = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(x[i:i + batch]).to(device)
        if size and t.shape[-1] != size:
            t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        f = model(t)
        if isinstance(f, (list, tuple)):  # Prithvi devolve tokens por camada
            f = f[-1].mean(dim=1)
        outs.append(f.reshape(f.shape[0], -1).cpu().numpy())
    return np.concatenate(outs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chips", required=True)
    ap.add_argument("--ano", type=int, default=2025)
    ap.add_argument("--modelo", default="ssl4eo", choices=["ssl4eo", "prithvi"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = np.load(a.chips, allow_pickle=True)
    yi = list(d["anos"]).index(a.ano)
    model, order = backbone(a.modelo)
    x = reorder(d["chips"][yi], list(d["bandas"]), order)
    size = 224 if a.modelo == "prithvi" else 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e = embed(model, x, size=size, device=device)
    df = pd.DataFrame(e, columns=[f"s2emb_{i:04d}" for i in range(e.shape[1])])
    df.insert(0, "parcela_id", d["parcelas"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} parcelas × {e.shape[1]} dimensões ({a.modelo}, {a.ano}) → {a.out}")


if __name__ == "__main__":
    main()
