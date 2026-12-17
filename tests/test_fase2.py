import numpy as np
import pytest
import torch

from flona.lidar.patches import CHANNELS, select_channels, tile
from flona.lidar.rasters import BANDS, rasterize_points
from flona.models.mae import MaskedAutoencoder, random_mask

from conftest import synthetic_forest, write_las


def test_rasterize_recovers_canopy_height(forest):
    stack, _ = rasterize_points(*forest, res=0.5)
    assert stack.shape[0] == len(BANDS)
    chm = stack[BANDS.index("chm")]
    assert 25 < np.nanmax(chm) < 32       # árvores de até 30 m
    assert np.nanmedian(stack[BANDS.index("dtm")]) == pytest.approx(851.25, abs=1.5)


def test_tile_and_mask_shapes(forest):
    stack, _ = rasterize_points(*forest, res=0.5)
    p, pos = tile(select_channels(stack), 64, 32)
    assert p.shape[1:] == (len(CHANNELS), 64, 64) and len(p) == len(pos) > 0
    m = random_mask(2, 64, 64, 8, 0.6)
    assert m.shape == (2, 1, 64, 64) and abs(m.mean().item() - 0.6) < 0.02


def test_mae_learns_and_embeds():
    torch.manual_seed(0)
    model = MaskedAutoencoder(len(CHANNELS))
    x = torch.randn(8, len(CHANNELS), 64, 64)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(15):
        loss, rec, _ = model(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert rec.shape == x.shape and losses[-1] < losses[0]
    model.eval()
    assert model.embed(x).shape == (8, 256)


def test_pipeline_end_to_end(tmp_path):
    """LAS → raster → recortes → pré-treino (1 época) → embedding de parcela."""
    import pandas as pd
    from flona.embed_plots import load_model, plot_embedding
    from flona.lidar.patches import build
    from flona.lidar.rasters import las_to_raster
    from flona.train_ssl import train

    for b in (1, 2):
        write_las(tmp_path / f"BLOCO_0{b}_LIDAR.las", synthetic_forest(seed=b))
        las_to_raster(tmp_path / f"BLOCO_0{b}_LIDAR.las", tmp_path / "r" / f"BLOCO_0{b}.tif", res=0.25)
    patches, blocks, mean, std = build(tmp_path / "r", 64, 48)
    assert set(blocks) == {1, 2}
    ckpt = train(patches, tmp_path / "ssl", epochs=1, batch_size=16, workers=0)
    model = load_model(ckpt)
    import rasterio
    with rasterio.open(tmp_path / "r" / "BLOCO_01.tif") as src:
        img = np.nan_to_num(select_channels(src.read()))
    e = plot_embedding(model, img, mean, std)
    assert e.shape == (512,) and np.isfinite(e).all()
    log = pd.read_csv(tmp_path / "ssl" / "log_treino.csv")
    assert len(log) == 1


def test_no_extrapolation_outside_rotated_plot():
    """Parcela girada 45°: os cantos do retângulo envolvente não podem receber altura inventada."""
    x, y, z, cls, inten, rgb, ret = synthetic_forest(seed=4)
    cx, cy = x.mean(), y.mean()
    xr = cx + (x - cx) * np.cos(np.pi / 4) - (y - cy) * np.sin(np.pi / 4)
    yr = cy + (x - cx) * np.sin(np.pi / 4) + (y - cy) * np.cos(np.pi / 4)
    stack, _ = rasterize_points(xr, yr, z, cls, inten, rgb, ret, res=0.5)
    chm, dens = stack[BANDS.index("chm")], stack[BANDS.index("densidade")]
    assert np.isnan(chm[0, 0]) and np.isnan(chm[-1, -1])          # cantos vazios
    frac_nan = np.isnan(chm).mean()
    assert 0.35 < frac_nan < 0.6                                     # ~metade do quadrado envolvente
    assert (stack[BANDS.index("r")][np.isnan(chm)] == 0).all()
    assert np.isfinite(chm[dens > 0]).all()
