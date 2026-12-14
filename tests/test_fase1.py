import numpy as np
import pandas as pd

from flona.allometry import biomass_kg, biomass_scheme
from flona.baseline import CorrelationFilter, run
from flona.inventory import clean_inventory
from flona.plots import aggregate_plots
from flona.splits import leave_block_out


def raw_inventory():
    return pd.DataFrame({
        "Bloco": [1, 1, 1, 1, 2], "Parcela": [1, 1, 1, 1, 3], "Faixa": [1, 1, 1, 2, 1],
        "Arvore": ["1", "1", "morta", "2", "242 A"], "Código": [0, 0, 0, 1, 0],
        "X": [0.5, 1, 2, 3, 4], "Y": [1, 2, 3, 4, 5], "Nome_Comum": ["Imbuia", "Araucária", "x", "y", "z"],
        "Nome_Cientifico": ["a", "b", "c", "d", "e"], "Gênero": ["Ocotea", "Araucaria", "Ilex", "Ilex", "Araucaria"],
        "Familia": ["f"] * 5, "CAP_2017": [230.4, "62,2", "Morta 2005", "Morta 2017", 100.0],
    })


def test_allometry_matches_excel_formula():
    # primeira linha do DADOS ATT1.xlsx: CAP 230,4 → DAP 73,34 → 2712,80 kg
    assert abs(biomass_kg(230.4 / np.pi) - 2712.796009) < 1e-3
    assert np.isclose(biomass_scheme([50], ["Araucaria"], "por_grupo")[0], biomass_kg(50, "araucaria"))


def test_clean_inventory_flags_and_unique_ids():
    t = clean_inventory(raw_inventory())
    assert t["morta"].tolist() == [False, False, True, True, False]
    assert t["ano_morte"].tolist()[2:4] == [2005, 2017]
    assert np.isclose(t.loc[1, "cap_cm"], 62.2)
    assert t["arvore_uid"].is_unique
    assert t["arvore_duplicada"].sum() == 2
    assert t["biomassa_kg"].isna().sum() == 2


def test_aggregate_plots_units():
    t = clean_inventory(raw_inventory())
    p = aggregate_plots(t, nominal_m2=2500).set_index("parcela_id")
    kg = t.loc[t.viva & (t.parcela_id == "BLOCO_01_P1"), "biomassa_kg"].sum()
    assert np.isclose(p.loc["BLOCO_01_P1", "biomassa_total_mgha"], kg / 1000 / 0.25)
    assert p.loc["BLOCO_01_P1", "n_mortas"] == 2


def test_correlation_filter_drops_duplicates():
    x = np.random.default_rng(0).normal(size=(30, 3))
    X = np.c_[x, x[:, 0] * 2 + 1e-6]
    assert len(CorrelationFilter(0.9).fit(X).keep_) == 3


def test_baseline_no_leakage_and_recovers_signal(tmp_path):
    rng = np.random.default_rng(1)
    n = 48
    df = pd.DataFrame({"parcela_id": [f"P{i}" for i in range(n)], "bloco": np.repeat(range(8), 6)})
    df["zq95"] = rng.uniform(15, 35, n)
    for k in range(6):
        df[f"ruido_{k}"] = rng.normal(size=n)
    df["biomassa_total_mgha"] = 5 * df["zq95"] + rng.normal(0, 5, n)
    folds = leave_block_out(df)
    assert all(not set(f["train"]) & set(f["test"]) for f in folds)
    m = run(df, folds, tmp_path, tag="teste").set_index("modelo")
    assert m.loc["ridge", "r2_agrupado"] > 0.8
    assert m.loc["media (nulo)", "r2_agrupado"] < 0.05
