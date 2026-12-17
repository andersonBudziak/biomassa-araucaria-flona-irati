"""Detecção de distúrbios por parcela na série Sentinel-2 (2017–2025) e atributos por parcela.

Para cada parcela e índice (NBR por padrão):
1. ajusta um modelo harmônico anual (média + 2 harmônicos) nos anos de referência;
2. calcula o resíduo padronizado (z) de cada observação posterior, usando o MAD da referência;
3. marca um distúrbio quando ``consec`` observações seguidas têm z < ``z_thr``;
   a recuperação é a primeira observação depois disso com z > −1.

Saídas: ``eventos_disturbio.csv`` e ``atributos_s2.parquet`` (colunas ``s2_*``).

    python -m flona.s2.disturbance --series C:/dev/flona_resultados/s2/serie_s2_parcelas.parquet --out C:/dev/flona_resultados/s2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _design(t: pd.DatetimeIndex) -> np.ndarray:
    doy = 2 * np.pi * t.dayofyear.values / 365.25
    return np.c_[np.ones(len(t)), np.sin(doy), np.cos(doy), np.sin(2 * doy), np.cos(2 * doy)]


def detect(dates, values, baseline_years=(2017, 2018, 2019), z_thr=-3.0, consec=2):
    t = pd.DatetimeIndex(pd.to_datetime(dates))
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    t, v = t[ok], v[ok]
    base = t.year.isin(baseline_years)
    if base.sum() < 8:
        return [], np.full(len(v), np.nan), t
    X = _design(t)
    beta, *_ = np.linalg.lstsq(X[base], v[base], rcond=None)
    res = v - X @ beta
    mad = 1.4826 * np.median(np.abs(res[base] - np.median(res[base]))) + 1e-6
    z = res / mad
    events, i = [], 0
    mon = ~base
    while i < len(z):
        if mon[i] and z[i] < z_thr and i + consec <= len(z) and np.all(z[i:i + consec] < z_thr):
            j = i
            while j < len(z) and z[j] <= -1:
                j += 1
            events.append({"inicio": t[i], "fim": t[j] if j < len(z) else pd.NaT,
                           "z_min": float(z[i:j].min()), "queda_max": float(res[i:j].min()),
                           "dias": int(((t[j] if j < len(z) else t[-1]) - t[i]).days)})
            i = j + 1
        else:
            i += 1
    return events, z, t


def theil_sen_per_year(dates, values) -> float:
    t = pd.DatetimeIndex(pd.to_datetime(dates))
    yrs = np.asarray((t - t.min()).days) / 365.25
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if ok.sum() < 10:
        return np.nan
    from scipy.stats import theilslopes

    return float(theilslopes(v[ok], yrs[ok])[0])


def features(series: pd.DataFrame, index="nbr", baseline_years=(2017, 2018, 2019), min_valid=0.6, recent=(2024, 2025)):
    s = series[series["frac_valida"] >= min_valid]
    ev_rows, feat = [], []
    for pid, g in s.groupby("parcela_id"):
        g = g.sort_values("data")
        evs, _, _ = detect(g["data"], g[index], baseline_years)
        for e in evs:
            ev_rows.append({"parcela_id": pid, "indice": index, **e})
        rec = g[g["data"].dt.year.isin(recent)]
        feat.append({
            "parcela_id": pid,
            "s2_n_disturbios": len(evs),
            "s2_maior_queda": min([e["queda_max"] for e in evs], default=0.0),
            "s2_tendencia_ndvi_ano": theil_sen_per_year(g["data"], g["ndvi"]),
            "s2_tendencia_nbr_ano": theil_sen_per_year(g["data"], g["nbr"]),
            "s2_ndvi_recente": rec["ndvi"].median(),
            "s2_nbr_recente": rec["nbr"].median(),
            "s2_n_obs": len(g),
        })
    return pd.DataFrame(ev_rows), pd.DataFrame(feat)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", default="nbr", choices=["nbr", "ndvi"])
    a = ap.parse_args(argv)
    series = pd.read_parquet(a.series)
    ev, feat = features(series, a.index)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "eventos_disturbio.csv", index=False)
    feat.to_parquet(out / "atributos_s2.parquet", index=False)
    print(f"{len(ev)} distúrbios em {ev['parcela_id'].nunique() if len(ev) else 0} parcelas; atributos: {feat.shape}")


if __name__ == "__main__":
    main()
