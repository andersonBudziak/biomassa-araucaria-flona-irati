"""Fase 1: planilhas → Python, biomassa por parcela, splits espaciais e baseline.

    python -m flona.phase1                 # usa configs/local.yaml
    python -m flona.phase1 --areas-csv x   # áreas por parcela sem precisar do GeoPackage

Saídas em ``results_root/fase1/``:
    arvores_2017.parquet, qualidade_inventario.json, parcelas_biomassa.csv,
    tabela_modelo.parquet, splits/leave_block_out.json, baseline/*
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import baseline
from .config import data_path, load_config, results_dir, seed_everything
from .inventory import quality_report, read_inventory
from .plots import aggregate_plots, model_table, plot_areas
from .splits import leave_block_out, save_splits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--areas-csv", default=None, help="CSV com parcela_id e area_m2 (alternativa ao gpkg)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    out = results_dir(cfg, "fase1")

    trees = read_inventory(data_path(cfg, cfg["inventory"]["xlsx"]), cfg["inventory"]["sheet"], cfg["inventory"]["allometry"])
    trees.to_parquet(out / "arvores_2017.parquet", index=False)
    q = quality_report(trees)
    (out / "qualidade_inventario.json").write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Inventário:", q)

    pc = cfg["plots"]
    areas = pd.read_csv(a.areas_csv) if a.areas_csv else plot_areas(data_path(cfg, pc["gpkg"]), pc["layer"])
    plots = aggregate_plots(trees, areas, pc["nominal_area_m2"])
    plots.to_csv(out / "parcelas_biomassa.csv", index=False)

    metrics = pd.read_csv(data_path(cfg, cfg["lidar"]["metrics_csv"]))
    table = model_table(plots, metrics, pc["exclude"])
    table.to_parquet(out / "tabela_modelo.parquet", index=False)
    print(f"Parcelas com LiDAR e campo: {len(table)} em {table['bloco'].nunique()} blocos")

    folds = leave_block_out(table)
    save_splits(folds, out / "splits" / "leave_block_out.json")
    m = baseline.run(table, folds, out / "baseline", tag="lidar_metricas", seed=cfg["seed"])
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
