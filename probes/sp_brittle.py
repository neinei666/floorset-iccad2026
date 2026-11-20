"""How brittle is a dense SP? Start from the row-tiling SP (density 1.0) and apply
random moves; see how fast density collapses. Also test 'same-row swaps' which
should preserve density.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
import math
import random

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
from sp_bench import decode_sp_fast, bbox, hpwl, spectral_orders
from sp_ceiling import row_tiling, sp_from_rows


def dens_of(gp, gm, w, h, areas):
    x, y = decode_sp_fast(gp, gm, w, h)
    W, H = bbox(x, y, w, h)
    return sum(areas) / (W * H), x, y


def main():
    ds = FloorplanDatasetLiteTest("../")
    rng = random.Random(0)
    for idx in (0, 30, 60, 99):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        a = [float(v) for v in area[:n]]
        order = list(spectral_orders(n, b2b)[0])
        groups, pos, W, H = row_tiling(n, a, order, aspect=1.0)
        w = [pos[i][2] for i in range(n)]
        h = [pos[i][3] for i in range(n)]
        gp, gm = sp_from_rows(groups)
        d0, _, _ = dens_of(gp, gm, w, h, a)

        # (1) arbitrary swap in gp
        ds_any = []
        for _ in range(50):
            g1 = gp[:]
            i, j = rng.sample(range(n), 2)
            g1[i], g1[j] = g1[j], g1[i]
            ds_any.append(dens_of(g1, gm, w, h, a)[0])

        # (2) swap two blocks that sit next to each other in the same row
        ds_row = []
        for g in groups:
            if len(g) < 2:
                continue
            g1 = gp[:]
            k = rng.randrange(len(g) - 1)
            i1 = g1.index(g[k]); i2 = g1.index(g[k + 1])
            g1[i1], g1[i2] = g1[i2], g1[i1]
            ds_row.append(dens_of(g1, gm, w, h, a)[0])

        # (3) swap elements of gm only
        ds_gm = []
        for _ in range(50):
            g2 = gm[:]
            i, j = rng.sample(range(n), 2)
            g2[i], g2[j] = g2[j], g2[i]
            ds_gm.append(dens_of(gp, g2, w, h, a)[0])

        print(f"idx {idx:>3} n={n:>3} init dens {d0:.3f} | "
              f"gp swap: med {np.median(ds_any):.3f} min {min(ds_any):.3f} | "
              f"same-row swap: med {np.median(ds_row):.3f} min {min(ds_row):.3f} | "
              f"gm swap: med {np.median(ds_gm):.3f} min {min(ds_gm):.3f}")


if __name__ == "__main__":
    main()
