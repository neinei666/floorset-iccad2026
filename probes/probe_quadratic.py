"""Does a quadratic (spring) placement recover the ground-truth geometry?

The dataset annotates net weights from the ground-truth distance, so minimising
sum w_ij ||c_i - c_j||^2 + sum w_ip ||c_i - p||^2 should land close to the GT
centroids.  If it does, "analytical placement + legalisation" is a strong route.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")
res = []
for idx in range(0, 100, 7):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    cx = np.zeros(n); cy = np.zeros(n)
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        cx[i] = (v[:, 0].min() + v[:, 0].max()) / 2
        cy[i] = (v[:, 1].min() + v[:, 1].max()) / 2

    Wb = np.zeros((n, n)); Wp = np.zeros(n); px = np.zeros(n); py = np.zeros(n)
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= i < n and 0 <= j < n and i != j:
            Wb[i, j] += wt; Wb[j, i] += wt
    for e in p2b:
        pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= bi < n and 0 <= pi < len(pins):
            Wp[bi] += wt
            px[bi] += wt * float(pins[pi][0])
            py[bi] += wt * float(pins[pi][1])

    L = np.diag(Wb.sum(1)) - Wb + np.diag(Wp)
    L += np.eye(n) * 1e-9
    qx = np.linalg.solve(L, px)
    qy = np.linalg.solve(L, py)

    # correlation with GT centres
    rx = np.corrcoef(qx, cx)[0, 1]
    ry = np.corrcoef(qy, cy)[0, 1]

    def hpwl(x, y):
        tot = 0.0
        for e in b2b:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if 0 <= i < n and 0 <= j < n:
                tot += wt * (abs(x[i] - x[j]) + abs(y[i] - y[j]))
        for e in p2b:
            pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
            if 0 <= bi < n and 0 <= pi < len(pins):
                tot += wt * (abs(x[bi] - float(pins[pi][0])) + abs(y[bi] - float(pins[pi][1])))
        return tot

    base = float(metrics[6]) + float(metrics[7])
    q = hpwl(qx, qy)
    res.append((idx, n, rx, ry, q / base))

print(f"{'idx':>3} {'n':>3} {'corr_x':>7} {'corr_y':>7} {'hpwl/base':>9}")
for r in res:
    print(f"{r[0]:>3} {r[1]:>3} {r[2]:>7.3f} {r[3]:>7.3f} {r[4]:>9.3f}")
arr = np.array([r[2:5] for r in res])
print("median corr_x %.3f  corr_y %.3f  hpwl/base %.3f" % tuple(np.median(arr, 0)))
