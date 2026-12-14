"""Limpeza do inventário de 2017 (planilha ``DADOS ATT1.xlsx``, aba ``FLONA``).

Problemas tratados (ver diagnóstico):
- CAP gravado como texto e misturado com "Morta 2005"/"Morta 2017" → ``cap_cm`` numérico + ``morta`` + ``ano_morte``;
- biomassa como fórmula do Excel (com ``#VALUE!`` nas mortas) → recalculada em código;
- número de árvore em texto e repetido → ``arvore_uid`` único e ``arvore_duplicada``.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .allometry import DAP_RANGE_CM, biomass_scheme

RENAME = {
    "Bloco": "bloco", "Parcela": "parcela", "Faixa": "faixa", "Arvore": "arvore_raw",
    "Código": "codigo", "X": "x_local_m", "Y": "y_local_m", "Nome_Comum": "nome_comum",
    "Nome_Cientifico": "nome_cientifico", "Gênero": "genero", "Familia": "familia",
    "CAP_2017": "cap_raw",
}
_MORTA = re.compile(r"morta\s*(\d{4})?", re.IGNORECASE)


def _parse_cap(value) -> tuple[float, bool, float]:
    """Devolve (cap_cm, morta, ano_morte)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, False, np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value), False, np.nan
    s = str(value).strip()
    m = _MORTA.search(s)
    if m:
        return np.nan, True, float(m.group(1)) if m.group(1) else np.nan
    try:
        return float(s.replace(",", ".")), False, np.nan
    except ValueError:
        return np.nan, False, np.nan


def clean_inventory(raw: pd.DataFrame, allometry: str = "geral") -> pd.DataFrame:
    df = raw.rename(columns=RENAME)[list(RENAME.values())].copy()
    for c in ("bloco", "parcela", "faixa", "codigo"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    parsed = df["cap_raw"].map(_parse_cap)
    df["cap_cm"] = [p[0] for p in parsed]
    df["morta"] = [p[1] for p in parsed]
    df["ano_morte"] = pd.array([p[2] for p in parsed], dtype="Float64").astype("Int64")
    # "morta" também aparece no número da árvore em alguns registros
    df.loc[df["arvore_raw"].astype(str).str.contains("morta", case=False, na=False), "morta"] = True
    df["cap_raw"] = df["cap_raw"].astype("string")
    df["dap_cm"] = df["cap_cm"] / np.pi
    df["viva"] = ~df["morta"] & df["dap_cm"].notna()
    df["dap_fora_intervalo"] = df["viva"] & ~df["dap_cm"].between(*DAP_RANGE_CM)
    df["biomassa_kg"] = np.where(df["viva"], biomass_scheme(df["dap_cm"], df["genero"], allometry), np.nan)
    df["araucaria"] = df["genero"].eq("Araucaria")

    key = ["bloco", "parcela", "faixa", "arvore_raw"]
    df["arvore_raw"] = df["arvore_raw"].astype(str).str.strip()
    df["arvore_duplicada"] = df.duplicated(key, keep=False)
    seq = df.groupby(key, dropna=False).cumcount()
    df["arvore_uid"] = (
        "B" + df["bloco"].astype(str).str.zfill(2) + "P" + df["parcela"].astype(str)
        + "F" + df["faixa"].astype(str) + "-" + df["arvore_raw"].str.replace(r"\s+", "_", regex=True)
        + np.where(seq > 0, "#" + (seq + 1).astype(str), "")
    )
    assert df["arvore_uid"].is_unique
    df["parcela_id"] = plot_id(df["bloco"], df["parcela"])
    return df


def plot_id(bloco, parcela) -> pd.Series:
    b = pd.Series(bloco).astype(int)
    p = pd.Series(parcela).astype(int)
    return "BLOCO_" + b.astype(str).str.zfill(2) + "_P" + p.astype(str)


def read_inventory(xlsx: str | Path, sheet: str = "FLONA", allometry: str = "geral") -> pd.DataFrame:
    raw = pd.read_excel(xlsx, sheet_name=sheet, dtype={"CAP_2017": object, "Arvore": object})
    return clean_inventory(raw, allometry)


def quality_report(df: pd.DataFrame) -> dict:
    return {
        "registros": int(len(df)),
        "vivas": int(df["viva"].sum()),
        "mortas": int(df["morta"].sum()),
        "sem_cap_e_nao_marcadas_mortas": int((~df["viva"] & ~df["morta"]).sum()),
        "araucarias_vivas": int((df["viva"] & df["araucaria"]).sum()),
        "dap_fora_intervalo": int(df["dap_fora_intervalo"].sum()),
        "ids_duplicados": int(df["arvore_duplicada"].sum()),
        "especies": int(df["nome_cientifico"].nunique()),
        "parcelas": int(df["parcela_id"].nunique()),
        "biomassa_total_t": float(df["biomassa_kg"].sum() / 1000),
    }
