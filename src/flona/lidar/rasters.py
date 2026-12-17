"""Nuvem LAS → rasters persistentes (DTM, CHM, intensidade, RGB, densidade).

Os LAS da FLONA (voo de 05/05/2025) já trazem a classe 2 (solo) e cor RGB por ponto.
O DTM é interpolado a partir dos pontos de solo; a altura normalizada é z − DTM(x, y);
o CHM é a altura máxima por célula. Saída: um GeoTIFF de 7 bandas por nuvem.

Fora da área com pontos, DTM e CHM ficam nodata e as demais bandas, 0 (sem extrapolação).

Bandas: 1 dtm, 2 chm, 3 intensidade (média dos primeiros retornos), 4–6 r, g, b
(média dos pontos do topo, 0–1) e 7 densidade (pontos/m²).

    python -m flona.lidar.rasters --glob "C:/dev/flona_dados/.../BLOCO_*_LIDAR.las" --out C:/dev/flona_resultados/rasters
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

BANDS = ["dtm", "chm", "intensidade", "r", "g", "b", "densidade"]


def _grid_stat(ix, iy, values, shape, how: str):
    out = np.full(shape, np.nan, dtype="float32")
    flat = iy * shape[1] + ix
    if how == "max":
        acc = np.full(shape[0] * shape[1], -np.inf)
        np.maximum.at(acc, flat, values)
        acc[np.isinf(acc)] = np.nan
    elif how == "min":
        acc = np.full(shape[0] * shape[1], np.inf)
        np.minimum.at(acc, flat, values)
        acc[np.isinf(acc)] = np.nan
    else:
        s = np.bincount(flat, weights=values, minlength=shape[0] * shape[1])
        n = np.bincount(flat, minlength=shape[0] * shape[1])
        with np.errstate(invalid="ignore"):
            acc = s / n
        if how == "count":
            acc = n.astype(float)
    out[:] = acc.reshape(shape)
    return out


def _fill(grid: np.ndarray, method: str = "linear") -> np.ndarray:
    from scipy.interpolate import griddata

    ok = np.isfinite(grid)
    if ok.all() or ok.sum() < 3:
        return grid
    yy, xx = np.nonzero(ok)
    qy, qx = np.nonzero(~ok)
    filled = grid.copy()
    filled[qy, qx] = griddata((yy, xx), grid[ok], (qy, qx), method=method)
    still = ~np.isfinite(filled)
    if still.any():
        filled[still] = griddata((yy, xx), grid[ok], np.nonzero(still), method="nearest")
    return filled


def rasterize_points(x, y, z, cls, intensity, rgb, return_num, res: float = 0.25, origin=None, shape=None):
    """Núcleo independente de arquivo (testável): devolve (stack [7,H,W], transform_tuple)."""
    x0 = np.floor(x.min() / res) * res if origin is None else origin[0]
    y1 = np.ceil(y.max() / res) * res if origin is None else origin[1]
    if shape is None:
        w = int(np.ceil((x.max() - x0) / res)) + 1
        h = int(np.ceil((y1 - y.min()) / res)) + 1
        shape = (h, w)
    ix = np.clip(((x - x0) / res).astype(int), 0, shape[1] - 1)
    iy = np.clip(((y1 - y) / res).astype(int), 0, shape[0] - 1)

    ground = cls == 2
    if ground.sum() < 10:
        raise ValueError("menos de 10 pontos de solo (classe 2): classifique o solo antes (ex.: CSF)")
    # DTM com resolução 4× mais grossa (menos buracos), depois reamostrado
    k = 4
    gshape = (int(np.ceil(shape[0] / k)), int(np.ceil(shape[1] / k)))
    dtm_c = _fill(_grid_stat(ix[ground] // k, iy[ground] // k, z[ground], gshape, "min"))
    dtm = np.kron(dtm_c, np.ones((k, k)))[: shape[0], : shape[1]].astype("float32")
    hag = z - dtm[iy, ix]

    # área coberta: células com ponto ou a até ~1 m de uma célula com ponto. Fora dela (ex.: cantos
    # do retângulo envolvente de parcelas giradas) nada é interpolado: CHM vira nodata e o resto 0.
    from scipy.ndimage import maximum_filter

    count = _grid_stat(ix, iy, np.ones_like(x), shape, "count")
    covered = maximum_filter(count > 0, size=max(3, int(round(1.0 / res)) * 2 + 1))
    chm = _grid_stat(ix, iy, np.clip(hag, 0, None), shape, "max")
    chm = _fill(chm, "nearest")  # só preenche buracos pequenos; o resto é mascarado abaixo
    chm = np.where(covered, np.nan_to_num(chm, nan=0.0), np.nan).astype("float32")
    first = return_num == 1
    inten = _grid_stat(ix[first], iy[first], intensity[first].astype(float), shape, "mean")
    top = hag >= (np.nan_to_num(chm)[iy, ix] - 1.0)  # pontos a até 1 m do topo da célula
    colors = [_grid_stat(ix[top], iy[top], rgb[:, i][top].astype(float) / 65535.0, shape, "mean") for i in range(3)]
    dens = count / (res * res)
    stack = np.stack([dtm, chm, inten, *colors, dens]).astype("float32")
    stack[2:6] = np.nan_to_num(stack[2:6], nan=0.0)
    stack[2:6][:, ~covered] = 0.0
    stack[0][~covered] = np.nan  # DTM também só onde há dado
    return stack, (x0, y1, res)


def las_to_raster(las_path: str | Path, out_path: str | Path, res: float = 0.25, crs: str = "EPSG:31982") -> Path:
    import laspy
    import rasterio
    from rasterio.transform import from_origin

    las = laspy.read(las_path)
    rgb = np.stack([las.red, las.green, las.blue], axis=1) if hasattr(las, "red") else np.zeros((len(las.x), 3))
    stack, (x0, y1, r) = rasterize_points(
        np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification),
        np.asarray(las.intensity), rgb, np.asarray(las.return_number), res,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=stack.shape[1], width=stack.shape[2], count=stack.shape[0],
                   dtype="float32", crs=crs, transform=from_origin(x0, y1, r, r), compress="deflate",
                   tiled=True, blockxsize=256, blockysize=256, nodata=np.nan)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(stack)
        for i, name in enumerate(BANDS, 1):
            dst.set_band_description(i, name)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.25)
    ap.add_argument("--crs", default="EPSG:31982")
    a = ap.parse_args(argv)
    files = sorted(glob.glob(a.glob))
    if not files:
        raise SystemExit(f"nenhum LAS em {a.glob}")
    for f in files:
        out = Path(a.out) / (Path(f).stem.replace("_LIDAR", "") + ".tif")
        if out.exists():
            print("já existe:", out.name)
            continue
        try:
            las_to_raster(f, out, a.res, a.crs)
            print("ok:", out.name)
        except ValueError as e:
            print("pulado:", Path(f).name, "-", e)


if __name__ == "__main__":
    main()
