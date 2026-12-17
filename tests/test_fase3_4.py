import numpy as np
import pandas as pd
import pytest
import torch

from flona.compare import build_sets, summary_table
from flona.s2.disturbance import detect, features
from flona.s2.embeddings import SSL4EO_ORDER, reorder
from flona.s2.stac import BANDS, plot_series, to_reflectance


def synthetic_series(pid="BLOCO_08_P1", disturb_at="2021-09-01", seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2017-01-01", "2025-12-31", freq="5D")
    doy = 2 * np.pi * d.dayofyear / 365.25
    nbr = 0.55 + 0.05 * np.sin(np.asarray(doy)) + rng.normal(0, 0.01, len(d))
    if disturb_at:
        k = np.asarray(d >= pd.Timestamp(disturb_at))
        rec = np.clip(np.asarray((d[k] - pd.Timestamp(disturb_at)).days) / 400, 0, 1)
        nbr[k] -= 0.25 * (1 - rec)
    return pd.DataFrame({"parcela_id": pid, "data": d, "nbr": nbr, "ndvi": nbr + 0.2, "frac_valida": 1.0})


def test_detects_synthetic_windthrow():
    s = synthetic_series()
    ev, z, t = detect(s["data"], s["nbr"])
    assert len(ev) == 1
    assert abs((ev[0]["inicio"] - pd.Timestamp("2021-09-01")).days) <= 10
    assert ev[0]["queda_max"] < -0.15


def test_no_false_alarm_on_stable_plot():
    s = synthetic_series(disturb_at=None, seed=3)
    assert detect(s["data"], s["nbr"])[0] == []


def test_features_table():
    s = pd.concat([synthetic_series("A"), synthetic_series("B", None, 1)])
    ev, f = features(s)
    f = f.set_index("parcela_id")
    assert f.loc["A", "s2_n_disturbios"] == 1 and f.loc["B", "s2_n_disturbios"] == 0
    assert set(ev["parcela_id"]) == {"A"}


def test_reflectance_offset_and_series():
    dates = pd.to_datetime(["2021-06-01", "2023-06-01"])
    r = to_reflectance(np.full((2, 3, 3), 2000), dates)
    assert np.allclose(r[0], 0.2) and np.allclose(r[1], 0.1)
    cube = {b: np.full((2, 9, 9), 0.1, "float32") for b in BANDS}
    cube["B08"][:] = 0.4
    scl = np.full((2, 9, 9), 4)
    scl[1] = 9  # nuvem na segunda data
    df = plot_series(cube, scl, dates, {"P": 4}, {"P": 4})
    assert np.isclose(df["ndvi"].iloc[0], 0.6) and np.isnan(df["ndvi"].iloc[1])


def test_reorder_bands_for_ssl4eo():
    chips = np.ones((2, len(BANDS), 32, 32), "float32")
    x = reorder(chips, BANDS, SSL4EO_ORDER)
    assert x.shape == (2, 13, 32, 32)
    assert x[:, SSL4EO_ORDER.index("B10")].sum() == 0 and x[:, SSL4EO_ORDER.index("B08")].mean() == 1


def test_ssl4eo_backbone_shape():
    pytest.importorskip("torchgeo")
    from flona.s2.embeddings import backbone, embed

    m, order = backbone("ssl4eo", pretrained=False)
    e = embed(m, np.random.rand(3, 13, 32, 32).astype("float32"), size=64)
    assert e.shape == (3, 2048)


def test_compare_sets_and_summary():
    base = pd.DataFrame({"parcela_id": list("abcd"), "bloco": [1, 1, 2, 2], "zq95": [1.0, 2, 3, 4],
                         "biomassa_total_mgha": [1.0, 2, 3, 4]})
    ssl = base[["parcela_id"]].assign(emb_000=[0.1, 0.4, 0.2, 0.3])
    s2a = base[["parcela_id"]].assign(s2_ndvi_recente=[0.8, 0.7, 0.9, 0.6])
    sets = build_sets(base, ssl, s2a, None)
    assert list(sets) == ["lidar_metricas", "cnn_ssl", "sentinel2", "fusao"]
    assert sets["cnn_ssl"][1] == ["emb_000"] and sets["sentinel2"][1] == ["s2_ndvi_recente"]
    assert set(sets["fusao"][1]) == {"zq95", "emb_000", "s2_ndvi_recente"}
    m = pd.DataFrame({"atributos": "x", "alvo": "y", "modelo": ["media (nulo)", "ridge"], "n": 4,
                      "rmse": [10.0, 8.0], "r2_agrupado": [0.0, 0.3]})
    assert summary_table(m)["ganho_vs_nulo_%"].iloc[0] == pytest.approx(20)
