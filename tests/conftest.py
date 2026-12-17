import numpy as np
import pytest


def synthetic_forest(n_trees=40, size=50.0, ground_z=850.0, seed=0, x0=500000.0, y0=7170000.0):
    """Nuvem sintética: solo inclinado + copas cônicas com cor e intensidade."""
    rng = np.random.default_rng(seed)
    gx, gy = rng.uniform(0, size, 20000), rng.uniform(0, size, 20000)
    gz = ground_z + 0.05 * gx + rng.normal(0, 0.05, gx.size)
    xs, ys, zs = [gx], [gy], [gz]
    for _ in range(n_trees):
        cx, cy, h, r = rng.uniform(0, size), rng.uniform(0, size), rng.uniform(10, 30), rng.uniform(2, 6)
        n = 600
        a, d = rng.uniform(0, 2 * np.pi, n), r * np.sqrt(rng.uniform(0, 1, n))
        px, py = cx + d * np.cos(a), cy + d * np.sin(a)
        pz = ground_z + 0.05 * px + h - (d / r) * h * 0.4
        xs.append(px), ys.append(py), zs.append(pz)
    x, y, z = np.concatenate(xs) + x0, np.concatenate(ys) + y0, np.concatenate(zs)
    cls = np.r_[np.full(gx.size, 2), np.full(x.size - gx.size, 1)].astype(np.uint8)
    inten = rng.integers(100, 4000, x.size).astype(np.uint16)
    rgb = rng.integers(0, 65535, (x.size, 3)).astype(np.uint16)
    ret = np.ones(x.size, np.uint8)
    return x, y, z, cls, inten, rgb, ret


@pytest.fixture
def forest():
    return synthetic_forest()


def write_las(path, pts):
    import laspy

    x, y, z, cls, inten, rgb, ret = pts
    h = laspy.LasHeader(point_format=3, version="1.2")
    h.offsets, h.scales = [x.min(), y.min(), z.min()], [0.001, 0.001, 0.001]
    las = laspy.LasData(h)
    las.x, las.y, las.z = x, y, z
    las.classification, las.intensity, las.return_number, las.number_of_returns = cls, inten, ret, ret
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.write(path)
