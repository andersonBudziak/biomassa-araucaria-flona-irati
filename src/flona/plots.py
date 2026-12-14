"""Agregação por parcela e junção com as métricas LiDAR."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .inventory import plot_id


def plot_areas(gpkg: str | Path | None, layer: str = "parcelas", nominal_m2: float = 2500.0) -> pd.DataFrame | None:
    """Área real das parcelas a partir do GeoPackage; ``None`` se o arquivo não existir."""
    if gpkg is None or not Path(gpkg).exists():
        return None
    import geopandas as gpd

    g = gpd.read_file(gpkg, layer=layer)
    out = pd.DataFrame({"parcela_id": plot_id(g["bloco_num"], g["parcela"]), "area_m2": g["area_m2"].astype(float)})
    return out


def aggregate_plots(trees: pd.DataFrame, areas: pd.DataFrame | None = None, nominal_m2: float = 2500.0) -> pd.DataFrame:
    live = trees[trees["viva"]]
    agg = live.groupby("parcela_id").agg(
        bloco=("bloco", "first"),
        parcela=("parcela", "first"),
        n_arvores_vivas=("arvore_uid", "size"),
        n_araucarias=("araucaria", "sum"),
        biomassa_total_kg=("biomassa_kg", "sum"),
        biomassa_araucaria_kg=("biomassa_kg", lambda s: s[live.loc[s.index, "araucaria"]].sum()),
        dap_medio_cm=("dap_cm", "mean"),
    )
    dead = trees[trees["morta"]].groupby("parcela_id").size().rename("n_mortas")
    agg = agg.join(dead).fillna({"n_mortas": 0}).reset_index()
    if areas is not None:
        agg = agg.merge(areas, on="parcela_id", how="left")
        agg["area_fonte"] = agg["area_m2"].notna().map({True: "gpkg", False: "nominal"})
        agg["area_m2"] = agg["area_m2"].fillna(nominal_m2)
    else:
        agg["area_m2"], agg["area_fonte"] = nominal_m2, "nominal"
    ha = agg["area_m2"] / 10_000
    agg["biomassa_total_mgha"] = agg["biomassa_total_kg"] / 1000 / ha
    agg["biomassa_araucaria_mgha"] = agg["biomassa_araucaria_kg"] / 1000 / ha
    agg["bloco"] = agg["bloco"].astype(int)
    return agg


def model_table(plots: pd.DataFrame, metrics: pd.DataFrame, exclude: list[str] = ()) -> pd.DataFrame:
    """Junta biomassa de campo e métricas LiDAR (só parcelas com status ok)."""
    m = metrics.copy()
    if "status" in m:
        m = m[m["status"].eq("ok")]
    m = m.drop(columns=[c for c in ("bloco",) if c in m], errors="ignore")
    t = plots.merge(m, on="parcela_id", how="inner")
    return t[~t["parcela_id"].isin(exclude)].reset_index(drop=True)


TARGETS = ["biomassa_total_mgha", "biomassa_araucaria_mgha"]
NON_FEATURES = {
    "parcela_id", "bloco", "parcela", "status", "erro_msg", "n_pontos_bruto", "n", "area", "area_m2",
    "area_m2_real", "area_fonte", "n_arvores_vivas", "n_araucarias", "n_mortas", "biomassa_total_kg",
    "biomassa_araucaria_kg", "dap_medio_cm", "densidade_pontos_m2", *TARGETS,
}


def feature_columns(df: pd.DataFrame, prefix: str | None = None) -> list[str]:
    cols = [c for c in df.select_dtypes("number").columns if c not in NON_FEATURES and df[c].notna().all()]
    cols = [c for c in cols if df[c].std() > 0]
    return [c for c in cols if prefix is None or c.startswith(prefix)]
