"""Embeddings por parcela com o codificador pré-treinado → tabela pronta para ``flona.baseline``.

Cada parcela (50×50 m = 200×200 px a 0,25 m) é cortada em recortes de 64×64 px;
o vetor da parcela é a média e o desvio dos vetores dos recortes (``emb_*``).

    python -m flona.embed_plots --rasters C:/dev/flona_resultados/rasters_parcelas \
        --patches C:/dev/flona_resultados/patches.npz --ckpt C:/dev/flona_resultados/ssl/melhor.pt \
        --table C:/dev/flona_resultados/fase1/tabela_modelo.parquet --out C:/dev/flona_resultados/fase2/tabela_ssl.parquet
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .lidar.patches import select_channels, tile
from .models.mae import MaskedAutoencoder


def load_model(ckpt_path, device="cpu") -> MaskedAutoencoder:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = MaskedAutoencoder(ck["in_ch"], ck["mask_patch"], ck["mask_ratio"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def plot_embedding(model, img: np.ndarray, mean, std, size=64, stride=32, device="cpu") -> np.ndarray:
    p, _ = tile(img, size, stride, min_valid=0.5)
    if len(p) == 0:
        return np.full(2 * model.encoder.out_dim, np.nan, dtype="float32")
    x = torch.from_numpy((p - mean[None, :, None, None]) / std[None, :, None, None]).float().to(device)
    views = [x, torch.flip(x, dims=(3,)), torch.rot90(x, 1, dims=(2, 3)), torch.rot90(x, 2, dims=(2, 3))]
    e = torch.stack([model.embed(v) for v in views]).mean(0).cpu().numpy()
    return np.concatenate([e.mean(0), e.std(0)]).astype("float32")


def plot_embeddings(rasters_dir, model, mean, std, device="cpu") -> pd.DataFrame:
    """Uma linha por parcela (BLOCO_XX_PY.tif) com as colunas emb_*."""
    import rasterio

    rows = []
    for f in sorted(Path(rasters_dir).glob("BLOCO_*_P?.tif")):
        m = re.search(r"BLOCO_(\d+)_P(\d)", f.name)
        with rasterio.open(f) as src:
            img = np.nan_to_num(select_channels(src.read()), nan=0.0)
        e = plot_embedding(model, img, mean, std, device=device)
        rows.append({"parcela_id": f"BLOCO_{int(m.group(1)):02d}_P{m.group(2)}", **{f"emb_{i:03d}": v for i, v in enumerate(e)}})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rasters", required=True, help="pasta com BLOCO_XX_PY.tif (um por parcela)")
    ap.add_argument("--patches", required=True, help="patches.npz do pré-treino (para a normalização)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--table", required=True, help="tabela_modelo.parquet da fase 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = np.load(a.patches)
    mean, std = norm["mean"], norm["std"]
    model = load_model(a.ckpt, device)
    emb = plot_embeddings(a.rasters, model, mean, std, device)
    table = pd.read_parquet(a.table)
    out = table.merge(emb, on="parcela_id", how="inner")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"{len(out)} parcelas com embedding ({emb.shape[1] - 1} dimensões) → {a.out}")


if __name__ == "__main__":
    main()
