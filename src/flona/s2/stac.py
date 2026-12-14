"""Sentinel-2 L2A de 2017 a 2025 via STAC (Microsoft Planetary Computer), recortado nas parcelas.

Gera, em ``--out``:
- ``serie_s2_parcelas.parquet``: uma linha por parcela e data, com as bandas (reflectância 0–1),
  NDVI, NBR e a fração de pixels válidos (máscara SCL: só vegetação, solo e água);
- ``chips_s2_anuais.npz``: composições medianas anuais de ``chip_px``×``chip_px`` pixels (10 m)
  centradas em cada parcela, para os modelos de fundação.

    python -m flona.s2.stac --gpkg .../FLONA_IRATI_100_PARCELAS.gpkg --out C:/dev/flona_resultados/s2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
VALID_SCL = (4, 5, 6)  # vegetação, solo exposto, água
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def to_reflectance(dn: np.ndarray, dates) -> np.ndarray:
    """Converte DN em reflectância. A partir de 25/01/2022 (baseline 04.00) o L2A tem offset de −1000."""
    dn = dn.astype("float32")
    offset = np.where(pd.to_datetime(dates) >= pd.Timestamp("2022-01-25"), 1000.0, 0.0)
    shape = (-1,) + (1,) * (dn.ndim - 1)
    return (dn - offset.reshape(shape)) / 10000.0


def indices(b: dict) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "ndvi": (b["B08"] - b["B04"]) / (b["B08"] + b["B04"]),
            "nbr": (b["B08"] - b["B12"]) / (b["B08"] + b["B12"]),
        }


def load_plots(gpkg, layer="parcelas", crs="EPSG:31982"):
    import geopandas as gpd

    from ..inventory import plot_id

    g = gpd.read_file(gpkg, layer=layer).to_crs(crs)
    g["parcela_id"] = plot_id(g["bloco_num"], g["parcela"]).values
    return g[["parcela_id", "geometry"]]


def plot_series(cube_vals: dict, scl: np.ndarray, dates, rows, cols, win: int = 2) -> pd.DataFrame:
    """Média por data na janela (2·win+1)² em volta do centro de cada parcela (núcleo testável).

    ``cube_vals``: banda → array [T, H, W] em reflectância; ``scl``: [T, H, W]."""
    out = []
    valid = np.isin(scl, VALID_SCL)
    for pid, r, c in rows_cols(rows, cols):
        sl = (slice(None), slice(max(r - win, 0), r + win + 1), slice(max(c - win, 0), c + win + 1))
        v = valid[sl]
        frac = v.mean(axis=(1, 2))
        rec = {"parcela_id": pid, "data": pd.to_datetime(dates), "frac_valida": frac}
        for k, arr in cube_vals.items():
            a = np.where(v, arr[sl], np.nan)
            with np.errstate(invalid="ignore"):
                rec[k] = np.nanmean(a.reshape(a.shape[0], -1), axis=1) if v.any() else np.full(len(dates), np.nan)
        out.append(pd.DataFrame(rec))
    df = pd.concat(out, ignore_index=True)
    df = df.assign(**indices({k: df[k].values for k in BANDS if k in df}))
    return df


def rows_cols(rows, cols):
    for pid in rows:
        yield pid, rows[pid], cols[pid]


def main(argv=None):  # pragma: no cover - precisa de internet
    import odc.stac
    import planetary_computer
    import pystac_client

    ap = argparse.ArgumentParser()
    ap.add_argument("--gpkg", required=True)
    ap.add_argument("--layer", default="parcelas")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--max-cloud", type=float, default=60)
    ap.add_argument("--chip-px", type=int, default=32)
    ap.add_argument("--crs", default="EPSG:31982")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    plots = load_plots(a.gpkg, a.layer, a.crs)
    half = a.chip_px * 10 / 2 + 50
    xmin, ymin, xmax, ymax = plots.total_bounds
    bbox_utm = (xmin - half, ymin - half, xmax + half, ymax + half)
    import geopandas as gpd
    from shapely.geometry import box

    bbox_ll = gpd.GeoSeries([box(*bbox_utm)], crs=a.crs).to_crs(4326).total_bounds
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=["sentinel-2-l2a"], bbox=list(bbox_ll), datetime=f"{a.start}/{a.end}",
                       query={"eo:cloud_cover": {"lt": a.max_cloud}}).item_collection()
    print(f"{len(items)} cenas Sentinel-2")
    ds = odc.stac.load(items, bands=BANDS + ["SCL"], crs=a.crs, resolution=10, bbox=list(bbox_ll),
                       groupby="solar_day", chunks={"time": 16})
    ds = ds.compute()
    dates = ds.time.values
    refl = {b: to_reflectance(ds[b].values, dates) for b in BANDS}
    scl = ds["SCL"].values
    x, y = ds.x.values, ds.y.values
    cent = plots.geometry.centroid
    rows = {p: int(np.abs(y - pt.y).argmin()) for p, pt in zip(plots.parcela_id, cent)}
    cols = {p: int(np.abs(x - pt.x).argmin()) for p, pt in zip(plots.parcela_id, cent)}
    series = plot_series(refl, scl, dates, rows, cols)
    series.to_parquet(out / "serie_s2_parcelas.parquet", index=False)
    print("série:", series.shape)

    # composições anuais (mediana dos pixels válidos) e recortes por parcela
    years = pd.to_datetime(dates).year
    valid = np.isin(scl, VALID_SCL)
    h = a.chip_px // 2
    chips, yrs = [], sorted(set(years))
    for yr in yrs:
        sel = years == yr
        comp = np.stack([np.nanmedian(np.where(valid[sel], refl[b][sel], np.nan), axis=0) for b in BANDS])
        chips.append(np.stack([comp[:, rows[p] - h: rows[p] + h, cols[p] - h: cols[p] + h] for p in plots.parcela_id]))
    np.savez_compressed(out / "chips_s2_anuais.npz", chips=np.stack(chips).astype("float32"), anos=np.array(yrs),
                        parcelas=plots.parcela_id.values, bandas=np.array(BANDS))
    print("recortes anuais:", np.stack(chips).shape)


if __name__ == "__main__":
    main()
