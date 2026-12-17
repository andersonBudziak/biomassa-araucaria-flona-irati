"""Modelos de referência com validação cruzada aninhada e espacial.

- Dobra externa: deixa um bloco inteiro de fora (``splits/leave_block_out.json``).
- Dobra interna: ``GroupKFold`` por bloco só no treino, para escolher hiperparâmetros e variáveis.
- A seleção de variáveis (filtro de correlação + ``SelectKBest``) roda dentro do pipeline,
  portanto nunca vê a parcela de teste. Isso corrige o vazamento do pipeline em R (nb06–nb10).

O mesmo código serve para qualquer tabela de atributos por parcela: métricas LiDAR,
embeddings da CNN autossupervisionada, embeddings do Sentinel-2 ou a fusão delas.

Uso:
    python -m flona.baseline --features tabela.parquet --splits splits.json --out resultados/baseline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .plots import TARGETS, feature_columns
from .splits import load_splits


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove uma de cada par de variáveis com |r| > limiar (ajustado só no treino)."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.abs(np.corrcoef(X, rowvar=False))
        r = np.nan_to_num(r)
        keep = []
        for j in range(X.shape[1]):
            if all(r[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


def _kbest(k):
    return SelectKBest(f_regression, k=k)


def model_zoo(seed: int = 42) -> dict[str, tuple[Pipeline, dict]]:
    corr = ("corr", CorrelationFilter(0.9))
    return {
        "media (nulo)": (Pipeline([("m", DummyRegressor())]), {}),
        "lm 1 variavel": (Pipeline([corr, ("sel", _kbest(1)), ("m", LinearRegression())]), {}),
        "ridge": (
            Pipeline([corr, ("sc", StandardScaler()), ("sel", _kbest(5)), ("m", Ridge())]),
            {"sel__k": [1, 3, 5, 10, "all"], "m__alpha": [0.1, 1, 10, 100]},
        ),
        "random forest": (
            Pipeline([corr, ("sel", _kbest(5)), ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1))]),
            {"sel__k": [3, 10, "all"], "m__max_features": [0.33, 1.0]},
        ),
    }


def _fit_inner(pipe, grid, X, y, groups):
    n_groups = len(np.unique(groups))
    if not grid or n_groups < 3:
        return clone(pipe).fit(X, y), {}
    # k maior que o número de colunas restantes não faz sentido: o SelectKBest usa "all" nesse caso
    gs = GridSearchCV(clone(pipe), grid, cv=GroupKFold(n_splits=min(4, n_groups)),
                      scoring="neg_root_mean_squared_error", error_score=np.nan)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_


def _safe_grid(grid: dict, n_features: int) -> dict:
    g = dict(grid)
    if "sel__k" in g:
        g["sel__k"] = sorted({k if k == "all" or k < n_features else "all" for k in g["sel__k"]}, key=str)
    return g


def evaluate(table: pd.DataFrame, features: list[str], folds: list[dict], target: str, seed: int = 42):
    """Devolve (previsões por parcela, métricas por modelo)."""
    idx = table.set_index("parcela_id")
    preds = []
    for name, (pipe, grid) in model_zoo(seed).items():
        for f in folds:
            tr, te = idx.loc[f["train"]], idx.loc[[p for p in f["test"] if p in idx.index]]
            if te.empty:
                continue
            model, params = _fit_inner(pipe, _safe_grid(grid, len(features)), tr[features].values,
                                       tr[target].values, tr["bloco"].values)
            p = model.predict(te[features].values)
            for pid, obs, pr in zip(te.index, te[target].values, p):
                preds.append({"modelo": name, "fold": f["fold"], "parcela_id": pid, "observado": obs,
                              "previsto": pr, "params": json.dumps(params, default=str)})
    preds = pd.DataFrame(preds)
    return preds, summarize(preds)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in preds.groupby("modelo", sort=False):
        e = g["previsto"] - g["observado"]
        ss_res, ss_tot = (e**2).sum(), ((g["observado"] - g["observado"].mean()) ** 2).sum()
        rows.append({"modelo": name, "n": len(g), "rmse": float(np.sqrt((e**2).mean())), "mae": float(e.abs().mean()),
                     "vies": float(e.mean()), "r2_agrupado": float(1 - ss_res / ss_tot)})
    return pd.DataFrame(rows)


def plot_obs_pred(preds: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(preds["modelo"]))
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4), sharex=True, sharey=True)
    lo, hi = preds[["observado", "previsto"]].min().min(), preds[["observado", "previsto"]].max().max()
    for ax, m in zip(np.atleast_1d(axes), models):
        g = preds[preds["modelo"] == m]
        ax.scatter(g["observado"], g["previsto"], s=14, alpha=0.75, color="#1f4e3d")
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls="--")
        s = summarize(g).iloc[0]
        ax.set_title(f"{m}\nR²={s.r2_agrupado:.2f}  RMSE={s.rmse:.1f}", fontsize=9)
        ax.set_xlabel("observado (Mg/ha)", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("previsto (Mg/ha)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(table: pd.DataFrame, folds: list[dict], out: Path, features: list[str] | None = None, tag: str = "lidar_metricas", seed: int = 42):
    out.mkdir(parents=True, exist_ok=True)
    features = features or feature_columns(table)
    all_metrics = []
    for target in TARGETS:
        if target not in table:
            continue
        preds, metrics = evaluate(table, features, folds, target, seed)
        preds.to_csv(out / f"previsoes_{tag}_{target}.csv", index=False)
        metrics.insert(0, "atributos", tag)
        metrics.insert(1, "alvo", target)
        metrics["n_atributos"] = len(features)
        all_metrics.append(metrics)
        plot_obs_pred(preds, out / f"obs_pred_{tag}_{target}.png", f"{tag} · {target} · validação por bloco")
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(out / f"metricas_{tag}.csv", index=False)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="parquet/csv com parcela_id, bloco, alvos e atributos")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="lidar_metricas")
    ap.add_argument("--prefix", default=None, help="usar só colunas com este prefixo (ex.: emb_)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    p = Path(a.features)
    table = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    m = run(table, load_splits(a.splits), Path(a.out), feature_columns(table, a.prefix), a.tag, a.seed)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
