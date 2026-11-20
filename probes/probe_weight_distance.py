"""Test the hypothesis from the FloorSet paper: net weights were sampled as a
function of the ground-truth distance (closer blocks get heavier nets).

If true, weighted HPWL is essentially a distance-reconstruction objective, and a
quadratic/analytical placement should recover a good geometry.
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
rows = []
for idx in range(len(ds)):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    cx = np.zeros(n); cy = np.zeros(n)
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        cx[i] = (v[:, 0].min() + v[:, 0].max()) / 2
        cy[i] = (v[:, 1].min() + v[:, 1].max()) / 2
    d, w = [], []
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if i < 0 or j < 0 or i >= n or j >= n:
            continue
        dist = abs(cx[i] - cx[j]) + abs(cy[i] - cy[j])
        d.append(dist); w.append(wt)
    d = np.array(d); w = np.array(w)
    if len(d) < 5:
        continue
    # Spearman correlation between distance and weight
    rho = np.corrcoef(np.argsort(np.argsort(d)), np.argsort(np.argsort(w)))[0, 1]
    # weight quantiles for near vs far pairs
    med = np.median(d)
    wn = w[d <= med].mean() if (d <= med).any() else 0
    wf = w[d > med].mean() if (d > med).any() else 0
    rows.append((idx, n, rho, wn, wf, len(d)))

rho = np.array([r[2] for r in rows])
print(f"cases: {len(rows)}")
print(f"spearman(dist, weight): med {np.median(rho):+.3f}  mean {rho.mean():+.3f}  "
      f"frac negative {np.mean(rho < 0):.2f}")
print("near vs far mean weight (first 8 cases):")
for r in rows[:8]:
    print(f"  idx {r[0]:>3} n={r[1]:>3} rho={r[2]:+.3f} near={r[3]:.4f} far={r[4]:.4f} "
          f"ratio={r[3]/max(r[4],1e-9):.1f} edges={r[5]}")
