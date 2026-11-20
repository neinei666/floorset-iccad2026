from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
﻿"""Mosaic test: a cross point is where 4 (or more) block corners meet."""
import os, sys
from collections import defaultdict
import numpy as np
ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
ds = FloorplanDatasetLiteTest("../")
crosses = []
for idx in range(len(ds)):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    pts = defaultdict(int)
    for i in range(n):
        v = polys[i][polys[i][:,0] != -1]
        x0, y0 = float(v[:,0].min()), float(v[:,1].min())
        x1, y1 = float(v[:,0].max()), float(v[:,1].max())
        for (px, py) in ((x0,y0),(x1,y0),(x0,y1),(x1,y1)):
            pts[(round(px,4), round(py,4))] += 1
    crosses.append(sum(1 for c in pts.values() if c >= 4))
crosses = np.array(crosses)
print("cases with >=1 cross:", int((crosses > 0).sum()), "/", len(crosses))
print("crosses per case: med", int(np.median(crosses)), "max", int(crosses.max()))
