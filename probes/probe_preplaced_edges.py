"""Are preplaced blocks on the ground-truth bounding-box boundary?"""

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
tot = on_left = on_right = on_top = on_bottom = 0
per_case = []
for idx in range(len(ds)):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    xy = np.zeros((n, 2)); wh = np.zeros((n, 2))
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        xy[i] = (v[:, 0].min(), v[:, 1].min())
        wh[i] = (v[:, 0].max() - xy[i][0], v[:, 1].max() - xy[i][1])
    x0, y0 = xy.min(0); x1, y1 = (xy + wh).max(0)
    pre = np.where(cons[:n, 1].numpy() != 0)[0]
    if len(pre) == 0:
        continue
    cnt = 0
    for i in pre:
        tot += 1
        l = abs(xy[i][0] - x0) < 1e-6
        r = abs(xy[i][0] + wh[i][0] - x1) < 1e-6
        b = abs(xy[i][1] - y0) < 1e-6
        t = abs(xy[i][1] + wh[i][1] - y1) < 1e-6
        on_left += l; on_right += r; on_top += t; on_bottom += b
        cnt += (l or r or t or b)
    per_case.append((idx, len(pre), cnt))

print(f"preplaced blocks: {tot}")
print(f"  on left {on_left}  right {on_right}  top {on_top}  bottom {on_bottom}")
print(f"  on at least one GT bbox edge: {sum(c for _, _, c in per_case)}/{tot} "
      f"({100*sum(c for _,_,c in per_case)/max(tot,1):.0f}%)")
print("worst cases (fewest on edge):", sorted(per_case, key=lambda t: t[2]/max(t[1],1))[:8])
