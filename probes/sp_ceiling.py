"""SP ceiling test: build the SP of a perfect (row-tiled) layout and decode it back.

If the decoder is correct, the decoded layout should reproduce the row tiling
(density ~1.0). This separates "SP cannot be dense" from "search cannot find a
dense SP".
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
import math

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
from sp_bench import decode_sp_fast, bbox, hpwl


def row_tiling(n, areas, order, aspect=1.0, nr=None):
    total = sum(areas)
    W = math.sqrt(total * aspect)
    if nr is None:
        nr = max(1, int(round(math.sqrt(n))))
    cum = np.cumsum([areas[i] for i in order])
    bounds, prev = [0], 0
    for k in range(1, nr):
        idx = int(np.searchsorted(cum, total * k / nr, side="left"))
        idx = min(max(idx, prev + 1), n - (nr - k))
        bounds.append(idx)
        prev = idx
    bounds.append(n)
    groups = [order[bounds[k]:bounds[k + 1]] for k in range(nr)]
    pos = [None] * n
    y = 0.0
    for g in groups:
        h = sum(areas[i] for i in g) / W
        x = 0.0
        for i in g:
            w = areas[i] / h
            pos[i] = (x, y, w, h)
            x += w
        y += h
    return groups, pos, W, y


def sp_from_rows(groups):
    gp = []
    for g in groups:            # bottom -> top
        gp.extend(g)
    gm = []
    for g in reversed(groups):  # top -> bottom
        gm.extend(g)
    return gp, gm


def main():
    ds = FloorplanDatasetLiteTest("../")
    dens, gaps, exact_cases = [], [], 0
    for idx in range(len(ds)):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        a = [float(v) for v in area[:n]]
        base_hpwl = float(metrics[-2]) + float(metrics[-1])
        order = list(range(n))
        groups, pos, W, H = row_tiling(n, a, order, aspect=1.0)
        w = [pos[i][2] for i in range(n)]
        h = [pos[i][3] for i in range(n)]
        gp, gm = sp_from_rows(groups)
        x, y = decode_sp_fast(gp, gm, w, h)
        Wd, Hd = bbox(x, y, w, h)
        dens.append(sum(a) / (Wd * Hd))
        gaps.append((hpwl(x, y, w, h, b2b, p2b, pins, n) - base_hpwl) / base_hpwl)
        # exact reproduction?
        ok = all(abs(x[i] - pos[i][0]) < 1e-6 and abs(y[i] - pos[i][1]) < 1e-6 for i in range(n))
        exact_cases += ok
        if idx % 10 == 0:
            print(f"idx {idx:>3} n={n:>3} bbox {W:.1f}x{H:.1f} -> {Wd:.1f}x{Hd:.1f}  "
                  f"dens {sum(a)/(Wd*Hd):.3f}  hpwl_gap {gaps[-1]:+.3f}  exact={ok}")
    print("density: med %.3f min %.3f" % (np.median(dens), min(dens)))
    print("hpwl gap: med %+.3f" % np.median(gaps))
    print("decoded == row tiling: %d/100 cases" % exact_cases)


if __name__ == "__main__":
    main()
