import numpy as np
import pandas as pd

from conftest import synthetic_forest, write_las


def test_renormalize_uses_only_kept_blocks():
    from flona.strict_ssl import renormalize

    rng = np.random.default_rng(0)
    raw = np.concatenate([rng.normal(0, 1, (10, 2, 4, 4)), rng.normal(10, 1, (10, 2, 4, 4))]).astype("float32")
    gm, gs = raw.mean(axis=(0, 2, 3)), raw.std(axis=(0, 2, 3))
    norm = (raw - gm[None, :, None, None]) / gs[None, :, None, None]
    keep = np.r_[np.ones(10, bool), np.zeros(10, bool)]
    x, m, s = renormalize(norm, gm, gs, keep)
    assert x.shape[0] == 10 and abs(m[0]) < 0.5 and abs(x.mean()) < 1e-4


def test_block_bootstrap_sign():
    from flona.strict_ssl import block_bootstrap_rmse_diff

    rng = np.random.default_rng(1)
    base = pd.DataFrame({"parcela_id": range(40), "bloco": np.repeat(range(8), 5), "observado": rng.normal(100, 20, 40)})
    good = base.assign(previsto=base["observado"] + rng.normal(0, 2, 40))
    bad = base.assign(previsto=100.0)
    point, lo, hi = block_bootstrap_rmse_diff(good, bad)
    assert point > 0 and lo > 0 and hi >= point


def test_strict_end_to_end(tmp_path):
    from flona.lidar.patches import build
    from flona.lidar.rasters import las_to_raster
    from flona.splits import leave_block_out, save_splits
    from flona.strict_ssl import main

    rows = []
    for b in (1, 2, 3):
        write_las(tmp_path / f"B{b}.las", synthetic_forest(seed=b))
        las_to_raster(tmp_path / f"B{b}.las", tmp_path / "rb" / f"BLOCO_0{b}.tif", res=0.25)
        for p in (1, 2):
            write_las(tmp_path / f"B{b}P{p}.las", synthetic_forest(n_trees=10 + 5 * p + b, size=50, seed=10 * b + p))
            las_to_raster(tmp_path / f"B{b}P{p}.las", tmp_path / "rp" / f"BLOCO_0{b}_P{p}.tif", res=0.25)
            rows.append({"parcela_id": f"BLOCO_0{b}_P{p}", "bloco": b, "biomassa_total_mgha": 100.0 + 10 * p + b,
                         "biomassa_araucaria_mgha": 30.0 + 5 * p})
    patches, blocks, mean, std = build(tmp_path / "rb", 64, 48)
    np.savez(tmp_path / "patches.npz", patches=patches, blocks=blocks, mean=mean, std=std)
    table = pd.DataFrame(rows)
    table.to_parquet(tmp_path / "tabela.parquet", index=False)
    save_splits(leave_block_out(table), tmp_path / "splits.json")
    args = ["--patches", str(tmp_path / "patches.npz"), "--rasters", str(tmp_path / "rp"),
            "--table", str(tmp_path / "tabela.parquet"), "--splits", str(tmp_path / "splits.json"),
            "--out", str(tmp_path / "out"), "--epochs", "1", "--batch-size", "16", "--workers", "0"]
    main(args)
    m = pd.read_csv(tmp_path / "out" / "metricas_estrito.csv")
    assert set(m["alvo"]) == {"biomassa_total_mgha", "biomassa_araucaria_mgha"}
    assert (m["n"] == 6).all()
    assert len(list((tmp_path / "out" / "dobras").glob("*/pronto.json"))) == 3
    main(args)  # retoma sem treinar de novo
