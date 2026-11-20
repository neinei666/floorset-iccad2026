from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys, statistics
import torch
import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")
rows = []
for idx in range(len(ds)):
    s = ds[idx]
    area, b2b, p2b, pins, cons = s["input"]
    polys, metrics = s["label"]
    n = int((area != -1).sum())
    # GT dims
    dims = []
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        dims.append((float(v[:, 0].max() - v[:, 0].min()), float(v[:, 1].max() - v[:, 1].min())))
    dims = np.array(dims)
    gt_area = float((dims[:, 0] * dims[:, 1]).sum())
    bb = float(metrics[0])
    fixed = cons[:n, 0] != 0
    pre = cons[:n, 1] != 0
    mib = cons[:n, 2]
    clus = cons[:n, 3]
    bnd = cons[:n, 4]
    nmib = int(mib.max()) if n else 0
    nclus = int(clus.max()) if n else 0
    nsoft = int((bnd != 0).sum())
    for g in range(1, nmib + 1):
        nsoft += max(0, int((mib == g).sum()) - 1)
    for g in range(1, nclus + 1):
        nsoft += max(0, int((clus == g).sum()) - 1)
    # area ratio between target area and gt w*h
    ratio = (area[:n].numpy() / np.clip(dims[:, 0] * dims[:, 1], 1e-9, None))
    nbe = int((b2b[:, 0] != -1).sum())
    rows.append(dict(idx=idx, n=n, ns=nsoft, fixed=int(fixed.sum()), pre=int(pre.sum()),
                     mibg=nmib, clusg=nclus, bnd=int((bnd != 0).sum()),
                     bbox=bb, sum_area=float(area[:n].sum()), gt_area=gt_area,
                     dens=gt_area / bb, ar_min=float(ratio.min()), ar_max=float(ratio.max()),
                     b2bwl=float(metrics[-2]), p2bwl=float(metrics[-1]),
                     edges=nbe, edge_frac=nbe / max(1, n * (n - 1) / 2),
                     npins=int(metrics[1])))

print(f"{'idx':>3} {'n':>3} {'Nsoft':>5} {'fix':>3} {'pre':>3} {'mib':>3} {'clu':>3} {'bnd':>3} "
      f"{'dens':>6} {'area':>8} {'b2bWL':>8} {'p2bWL':>7} {'edges':>5} {'efrac':>5}")
for r in rows[::7] + [rows[-1]]:
    print(f"{r['idx']:>3} {r['n']:>3} {r['ns']:>5} {r['fixed']:>3} {r['pre']:>3} {r['mibg']:>3} "
          f"{r['clusg']:>3} {r['bnd']:>3} {r['dens']:>6.3f} {r['bbox']:>8.0f} {r['b2bwl']:>8.2f} "
          f"{r['p2bwl']:>7.2f} {r['edges']:>5} {r['edge_frac']:>5.2f}")

def stat(key):
    v = np.array([r[key] for r in rows], dtype=float)
    return f"{key:>10}: min={v.min():.3f} med={np.median(v):.3f} mean={v.mean():.3f} max={v.max():.3f}"
for k in ["ns", "fixed", "pre", "mibg", "clusg", "bnd", "dens", "b2bwl", "p2bwl", "edge_frac", "ar_min", "ar_max"]:
    print(stat(k))
print("total cases:", len(rows))
print("cases with zero Nsoft:", sum(1 for r in rows if r["ns"] == 0))
print("cases with zero b2b edges:", sum(1 for r in rows if r["edges"] == 0))
print("cases with zero p2b WL:", sum(1 for r in rows if r["p2bwl"] == 0))
print("GT area==sum_area sum:", sum(1 for r in rows if abs(r["gt_area"] - r["sum_area"]) < 1e-6), "/", len(rows))
