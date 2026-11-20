from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿import os, sys
import numpy as np
ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
ds = FloorplanDatasetLiteTest("../")
idx = 0
area, b2b, p2b, pins, cons = ds[idx]["input"]
polys, metrics = ds[idx]["label"]
n = int((area != -1).sum())
cx = np.zeros(n); cy = np.zeros(n)
for i in range(n):
    v = polys[i][polys[i][:, 0] != -1]
    cx[i] = (v[:,0].min()+v[:,0].max())/2; cy[i] = (v[:,1].min()+v[:,1].max())/2
rows = []
for e in b2b:
    i,j,w = int(e[0]), int(e[1]), float(e[2])
    if i < 0: continue
    d = abs(cx[i]-cx[j]) + abs(cy[i]-cy[j])
    rows.append((w, d, i, j))
rows.sort(reverse=True)
print("case 0: heaviest 6 edges (weight, GT manhattan distance, i, j)")
for r in rows[:6]:
    print(f"  w={r[0]:.4f}  dist={r[1]:6.1f}  ({r[2]},{r[3]})")
print("lightest 6 edges")
for r in rows[-6:]:
    print(f"  w={r[0]:.4f}  dist={r[1]:6.1f}  ({r[2]},{r[3]})")
print(f"n_edges={len(rows)}  GT bbox={(metrics[0])}")
print("weights min/max:", round(min(r[0] for r in rows),5), round(max(r[0] for r in rows),5))
