"""Fase 4: junta atributos, roda todos os conjuntos com os mesmos splits e compara.

    python -m flona.compare --fase1 C:/dev/flona_resultados/fase1 \
        --ssl C:/dev/flona_resultados/fase2/tabela_ssl.parquet \
        --s2-atributos C:/dev/flona_resultados/s2/atributos_s2.parquet \
        --s2-emb C:/dev/flona_resultados/s2/embeddings_s2.parquet \
        --out C:/dev/flona_resultados/fase4

Qualquer entrada ausente é pulada. Conjuntos avaliados: métricas LiDAR (fase 1), embeddings
da CNN autossupervisionada, Sentinel-2 (atributos + embeddings) e a fusão de tudo.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import baseline
from .plots import feature_columns
from .splits import load_splits


def build_sets(base: pd.DataFrame, ssl: pd.DataFrame | None, s2a: pd.DataFrame | None, s2e: pd.DataFrame | None) -> dict:
    lidar_cols = feature_columns(base)
    sets = {"lidar_metricas": (base, lidar_cols)}
    fused = base.copy()
    if ssl is not None:
        emb = ssl[["parcela_id"] + [c for c in ssl if c.startswith("emb_")]]
        fused = fused.merge(emb, on="parcela_id", how="inner")
        sets["cnn_ssl"] = (fused, feature_columns(fused, "emb_"))
    for extra in (s2a, s2e):
        if extra is not None:
            fused = fused.merge(extra, on="parcela_id", how="inner")
    if s2a is not None or s2e is not None:
        sets["sentinel2"] = (fused, feature_columns(fused, "s2"))
    if len(sets) > 1:
        sets["fusao"] = (fused, feature_columns(fused))
    return sets


def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (atr, alvo), g in metrics.groupby(["atributos", "alvo"], sort=False):
        null = g[g["modelo"] == "media (nulo)"].iloc[0]
        best = g[g["modelo"] != "media (nulo)"].sort_values("rmse").iloc[0]
        rows.append({"atributos": atr, "alvo": alvo, "melhor_modelo": best["modelo"], "n": int(best["n"]),
                     "rmse": best["rmse"], "r2_agrupado": best["r2_agrupado"], "rmse_nulo": null["rmse"],
                     "ganho_vs_nulo_%": 100 * (1 - best["rmse"] / null["rmse"])})
    return pd.DataFrame(rows)


def plot_summary(s: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, s["alvo"].nunique(), figsize=(5 * s["alvo"].nunique(), 3.2), squeeze=False)
    for ax, (alvo, g) in zip(axes[0], s.groupby("alvo", sort=False)):
        ax.barh(g["atributos"], g["rmse"], color="#1f4e3d", label="melhor modelo")
        ax.scatter(g["rmse_nulo"], g["atributos"], color="#c0392b", zorder=3, label="prever a média")
        ax.set_title(alvo, fontsize=10)
        ax.set_xlabel("RMSE (Mg/ha), validação deixando um bloco de fora", fontsize=8)
        ax.invert_yaxis()
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _read(p):
    if not p:
        return None
    p = Path(p)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase1", required=True)
    ap.add_argument("--ssl")
    ap.add_argument("--s2-atributos")
    ap.add_argument("--s2-emb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    f1 = Path(a.fase1)
    base = pd.read_parquet(f1 / "tabela_modelo.parquet")
    folds = load_splits(f1 / "splits" / "leave_block_out.json")
    out = Path(a.out)
    all_m = []
    for tag, (table, cols) in build_sets(base, _read(a.ssl), _read(a.s2_atributos), _read(a.s2_emb)).items():
        keep = set(table["parcela_id"])
        fl = [{**f, "train": [p for p in f["train"] if p in keep], "test": [p for p in f["test"] if p in keep]} for f in folds]
        print(f"→ {tag}: {len(table)} parcelas, {len(cols)} atributos")
        all_m.append(baseline.run(table, fl, out / tag, cols, tag, a.seed))
    metrics = pd.concat(all_m, ignore_index=True)
    metrics.to_csv(out / "metricas_todos.csv", index=False)
    s = summary_table(metrics)
    s.to_csv(out / "comparacao.csv", index=False)
    plot_summary(s, out / "comparacao.png")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
