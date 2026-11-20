from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿"""Verify the "grid + merge" hypothesis: in such a layout all block edges lie on a
small set of x and y coordinates (the grid lines)."""
import os, sys
import numpy as np
ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
ds = FloorplanDatasetLiteTest("../")
rows = []
for idx in range(len(ds)):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    xs, ys = set(), set()
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        xs.update(np.round(v[:, 0], 3).tolist())
        ys.update(np.round(v[:, 1], 3).tolist())
    rows.append((idx, n, len(xs), len(ys)))
x_ratio = np.array([r[2] / r[1] for r in rows])
y_ratio = np.array([r[3] / r[1] for r in rows])
print(f"distinct x coords / n : med {np.median(x_ratio):.2f} min {x_ratio.min():.2f} max {x_ratio.max():.2f}")
print(f"distinct y coords / n : med {np.median(y_ratio):.2f} min {y_ratio.min():.2f} max {y_ratio.max():.2f}")
print("if layouts were a random rectangular dissection, edges would be ~2n distinct values (ratio ~2)")
for r in rows[:6]:
    print(f"  idx {r[0]:>2} n={r[1]:>3} distinct x={r[2]:>3} distinct y={r[3]:>3}")
