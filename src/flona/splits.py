"""Divisões espaciais salvas em disco, para que todos os modelos usem exatamente as mesmas dobras."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def leave_block_out(table: pd.DataFrame, group_col: str = "bloco") -> list[dict]:
    folds = []
    for b in sorted(table[group_col].unique()):
        test = table.loc[table[group_col] == b, "parcela_id"].tolist()
        train = table.loc[table[group_col] != b, "parcela_id"].tolist()
        folds.append({"fold": f"{group_col}_{int(b):02d}", "train": train, "test": test})
    return folds


def save_splits(folds: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(folds, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
