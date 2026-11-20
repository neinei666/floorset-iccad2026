"""After a topology move drops density, can shape coordinate-descent recover it?"""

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
from sp_shape import shape_cd


def main():
    ds = FloorplanDatasetLiteTest("../")
    rng = random.Random(1)
    for idx in (0, 30, 60):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        a = [float(v) for v in area[:n]]
        base_hpwl = float(metrics[-2]) + float(metrics[-1])
        order = list(spectral_orders(n, b2b)[0])
        groups, pos, W, H = row_tiling(n, a, order, aspect=1.0)
        w = [pos[i][2] for i in range(n)]
        h = [pos[i][3] for i in range(n)]
        gp, gm = sp_from_rows(groups)

        rows = []
        for _ in range(8):
            g1 = gp[:]
            i, j = rng.sample(range(n), 2)
            g1[i], g1[j] = g1[j], g1[i]
            x, y = decode_sp_fast(g1, gm, w, h)
            W1, H1 = bbox(x, y, w, h)
            d1 = sum(a) / (W1 * H1)
            g1_gap = (hpwl(x, y, w, h, b2b, p2b, pins, n) - base_hpwl) / base_hpwl
            w2, h2, x2, y2, W2, H2 = shape_cd(g1, gm, a, w, h, sweeps=2)
            d2 = sum(a) / (W2 * H2)
            g2_gap = (hpwl(x2, y2, w2, h2, b2b, p2b, pins, n) - base_hpwl) / base_hpwl
            rows.append((d1, d2, g1_gap, g2_gap))
        arr = np.array(rows)
        print(f"idx {idx:>3} n={n:>3}: density {arr[:,0].mean():.3f} -> {arr[:,1].mean():.3f} | "
              f"hpwl gap {arr[:,2].mean():+.3f} -> {arr[:,3].mean():+.3f} | "
              f"recovered >=0.97: {(arr[:,1] >= 0.97).sum()}/8")


if __name__ == "__main__":
    main()
