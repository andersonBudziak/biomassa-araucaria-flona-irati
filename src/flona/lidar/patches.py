"""Rasters por bloco → recortes (patches) normalizados para o pré-treino autossupervisionado.

    python -m flona.lidar.patches --rasters C:/dev/flona_resultados/rasters --out C:/dev/flona_resultados/patches.npz
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

from .rasters import BANDS

CHANNELS = ["chm", "intensidade", "r", "g", "b", "densidade"]  # o DTM absoluto fica de fora


def select_channels(stack: np.ndarray) -> np.ndarray:
    return np.stack([stack[BANDS.index(c)] for c in CHANNELS]).astype("float32")


def tile(img: np.ndarray, size: int = 64, stride: int = 48, min_valid: float = 0.8):
    """img [C,H,W] → patches [N,C,size,size] e posições (linha, coluna). Descarta recortes vazios."""
    c, h, w = img.shape
    out, pos = [], []
    if c == len(CHANNELS):
        from scipy.ndimage import maximum_filter

        # célula válida = há ponto nela ou numa vizinha (tolera células vazias isoladas)
        valid = maximum_filter(img[CHANNELS.index("densidade")] > 0, size=3)
    else:
        valid = np.ones((h, w), bool)
    for r in range(0, max(h - size, 0) + 1, stride):
        for q in range(0, max(w - size, 0) + 1, stride):
            if valid[r : r + size, q : q + size].mean() >= min_valid:
                out.append(img[:, r : r + size, q : q + size])
                pos.append((r, q))
    if not out:
        return np.zeros((0, c, size, size), "float32"), np.zeros((0, 2), int)
    return np.stack(out), np.array(pos)


def channel_stats(patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = patches.mean(axis=(0, 2, 3))
    std = patches.std(axis=(0, 2, 3)) + 1e-6
    return mean.astype("float32"), std.astype("float32")


def _block_of(name: str) -> int:
    m = re.search(r"BLOCO_(\d+)", name)
    return int(m.group(1)) if m else -1


def build(rasters_dir: str | Path, size: int = 64, stride: int = 48, pattern: str = "BLOCO_??.tif"):
    import rasterio

    all_p, blocks = [], []
    for f in sorted(Path(rasters_dir).glob(pattern)):
        with rasterio.open(f) as src:
            img = np.nan_to_num(select_channels(src.read()), nan=0.0)
        p, _ = tile(img, size, stride)
        all_p.append(p)
        blocks += [_block_of(f.name)] * len(p)
        print(f.name, len(p), "recortes")
    patches = np.concatenate(all_p)
    mean, std = channel_stats(patches)
    return ((patches - mean[None, :, None, None]) / std[None, :, None, None]).astype("float16"), np.array(blocks), mean, std


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rasters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=48)
    a = ap.parse_args(argv)
    patches, blocks, mean, std = build(a.rasters, a.size, a.stride)
    np.savez_compressed(a.out, patches=patches, blocks=blocks, mean=mean, std=std, channels=np.array(CHANNELS))
    print(f"{len(patches)} recortes de {len(set(blocks))} blocos → {a.out}")


if __name__ == "__main__":
    main()
