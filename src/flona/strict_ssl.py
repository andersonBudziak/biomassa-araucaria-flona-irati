"""Teste estrito da CNN autossupervisionada: o bloco de teste fica fora também do pré-treino.

Para cada dobra (um bloco de fora):
1. normaliza os recortes só com os blocos de treino e pré-treina a CNN sem o bloco de teste;
2. gera os embeddings de todas as parcelas com esse codificador;
3. avalia os modelos só naquela dobra (seleção e hiperparâmetros dentro dos blocos de treino).

No fim, compara com prever a média e, se informado, com o resultado transdutivo da fase 2,
usando intervalos de 95 % por bootstrap de blocos. Cada dobra é salva ao terminar; rodar de novo
retoma de onde parou.

    python -m flona.strict_ssl --patches R/patches.npz --rasters R/rasters_parcelas \
        --table R/fase1/tabela_modelo.parquet --splits R/fase1/splits/leave_block_out.json \
        --transdutivo R/fase2/baseline --lidar R/fase1/baseline --out R/fase2_estrito
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baseline import evaluate, summarize
from .embed_plots import load_model, plot_embeddings
from .plots import TARGETS, feature_columns
from .splits import load_splits
from .train_ssl import train


def fold_block(fold: dict, table: pd.DataFrame) -> int:
    blocks = table.loc[table["parcela_id"].isin(fold["test"]), "bloco"].unique()
    assert len(blocks) == 1, fold["fold"]
    return int(blocks[0])


def renormalize(norm_patches: np.ndarray, mean: np.ndarray, std: np.ndarray, keep: np.ndarray):
    """Desfaz a normalização global e normaliza com estatísticas só dos recortes mantidos."""
    raw = norm_patches[keep].astype("float32") * std[None, :, None, None] + mean[None, :, None, None]
    m = raw.mean(axis=(0, 2, 3)).astype("float32")
    s = (raw.std(axis=(0, 2, 3)) + 1e-6).astype("float32")
    return ((raw - m[None, :, None, None]) / s[None, :, None, None]).astype("float32"), m, s


def block_bootstrap_rmse_diff(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 42):
    """IC 95 % de RMSE(b) − RMSE(a), reamostrando blocos inteiros (positivo = a erra menos)."""
    m = a.merge(b, on=["parcela_id", "bloco", "observado"], suffixes=("_a", "_b"))
    ea, eb = (m["previsto_a"] - m["observado"]) ** 2, (m["previsto_b"] - m["observado"]) ** 2
    blocks = m["bloco"].unique()
    idx = {k: np.flatnonzero(m["bloco"].values == k) for k in blocks}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.choice(blocks, len(blocks), replace=True)])
        diffs.append(np.sqrt(eb.values[rows].mean()) - np.sqrt(ea.values[rows].mean()))
    point = np.sqrt(eb.mean()) - np.sqrt(ea.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", required=True)
    ap.add_argument("--rasters", required=True, help="pasta com os rasters das parcelas")
    ap.add_argument("--table", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--transdutivo", default=None, help="pasta fase2/baseline com previsoes_cnn_ssl_*.csv")
    ap.add_argument("--lidar", default=None, help="pasta fase1/baseline com previsoes_lidar_metricas_*.csv")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.patches)
    patches, blocks, g_mean, g_std = d["patches"], d["blocks"], d["mean"], d["std"]
    table = pd.read_parquet(a.table)
    folds = load_splits(a.splits)

    for i, f in enumerate(folds, 1):
        fdir = out / "dobras" / f["fold"]
        if (fdir / "pronto.json").exists():
            print(f"[{i}/{len(folds)}] {f['fold']}: já feito")
            continue
        t0 = time.time()
        b = fold_block(f, table)
        keep = blocks != b
        x, mean, std = renormalize(patches, g_mean, g_std, keep)
        print(f"[{i}/{len(folds)}] {f['fold']}: pré-treino sem o bloco {b} ({keep.sum()} de {len(keep)} recortes)")
        ckpt = train(x, fdir / "ssl", a.epochs, a.batch_size, seed=a.seed, workers=a.workers, device=device)
        model = load_model(ckpt, device)
        emb = plot_embeddings(a.rasters, model, mean, std, device)
        t = table.merge(emb, on="parcela_id", how="inner")
        cols = feature_columns(t, "emb_")
        for target in TARGETS:
            preds, _ = evaluate(t, cols, [f], target, a.seed)
            preds.insert(1, "alvo", target)
            preds.to_csv(fdir / f"previsoes_{target}.csv", index=False)
        (fdir / "pronto.json").write_text(json.dumps({"bloco": b, "minutos": round((time.time() - t0) / 60, 1)}))
        (fdir / "ssl" / "ultimo.pt").unlink(missing_ok=True)  # mantém só o melhor.pt

    preds = pd.concat([pd.read_csv(p) for p in sorted((out / "dobras").glob("*/previsoes_*.csv"))], ignore_index=True)
    preds = preds.merge(table[["parcela_id", "bloco"]], on="parcela_id")
    preds.to_csv(out / "previsoes_estrito.csv", index=False)
    rows, ci = [], []
    for target, g in preds.groupby("alvo", sort=False):
        m = summarize(g)
        m.insert(0, "alvo", target)
        rows.append(m)
        nulo = g[g["modelo"] == "media (nulo)"]
        ridge = g[g["modelo"] == "ridge"]
        ci.append({"alvo": target, "comparacao": "estrito ridge vs media",
                   **dict(zip(["ganho_rmse", "ic95_inf", "ic95_sup"], block_bootstrap_rmse_diff(ridge, nulo)))})
        if a.transdutivo:
            tr = pd.read_csv(Path(a.transdutivo) / f"previsoes_cnn_ssl_{target}.csv")
            tr = tr[tr["modelo"] == "ridge"].merge(table[["parcela_id", "bloco"]], on="parcela_id")
            ci.append({"alvo": target, "comparacao": "estrito ridge vs transdutivo ridge",
                       **dict(zip(["ganho_rmse", "ic95_inf", "ic95_sup"], block_bootstrap_rmse_diff(ridge, tr)))})
        if a.lidar:
            li = pd.read_csv(Path(a.lidar) / f"previsoes_lidar_metricas_{target}.csv")
            li = li[li["modelo"] == "ridge"].merge(table[["parcela_id", "bloco"]], on="parcela_id")
            ci.append({"alvo": target, "comparacao": "estrito ridge vs metricas LiDAR ridge",
                       **dict(zip(["ganho_rmse", "ic95_inf", "ic95_sup"], block_bootstrap_rmse_diff(ridge, li)))})
    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(out / "metricas_estrito.csv", index=False)
    ci = pd.DataFrame(ci)
    ci.to_csv(out / "intervalos_bootstrap.csv", index=False)
    print(metrics.round(3).to_string(index=False))
    print("\nGanho de RMSE (Mg/ha; positivo = o primeiro erra menos), IC 95 % por bootstrap de blocos:")
    print(ci.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
