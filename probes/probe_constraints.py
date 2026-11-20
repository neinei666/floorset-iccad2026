from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys
import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")

pre_pos, fix_dims, mib_spread, clus_sizes, bmask = [], [], [], [], []
for idx in range(len(ds)):
    s = ds[idx]
    area, b2b, p2b, pins, cons = s["input"]
    polys, metrics = s["label"]
    n = int((area != -1).sum())
    dims, xy = [], []
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        x0, y0 = float(v[:, 0].min()), float(v[:, 1].min())
        x1, y1 = float(v[:, 0].max()), float(v[:, 1].max())
        dims.append((x1 - x0, y1 - y0)); xy.append((x0, y0))
    dims = np.array(dims); xy = np.array(xy)
    pre = cons[:n, 1].numpy() != 0
    fix = cons[:n, 0].numpy() != 0
    for i in np.where(pre)[0]:
        pre_pos.append((idx, int(i), xy[i][0], xy[i][1], dims[i][0], dims[i][1]))
    for i in np.where(fix)[0]:
        fix_dims.append((idx, int(i), dims[i][0], dims[i][1], float(area[i])))
    mib = cons[:n, 2].numpy()
    for g in range(1, int(mib.max()) + 1 if mib.max() > 0 else 1):
        sel = np.where(mib == g)[0]
        if len(sel) > 1:
            a = area[sel].numpy()
            mib_spread.append((idx, len(sel), float(a.min()), float(a.max()), float((a.max() - a.min()) / a.min())))
    cl = cons[:n, 3].numpy()
    for g in range(1, int(cl.max()) + 1):
        sel = np.where(cl == g)[0]
        if len(sel):
            clus_sizes.append((idx, int(g), len(sel), float(area[sel].numpy().sum())))
    bnd = cons[:n, 4].numpy()
    for b in bnd[bnd != 0]:
        bmask.append(int(b))

print("preplaced blocks: %d over %d cases" % (len(pre_pos), len({p[0] for p in pre_pos})))
print("  first 12 (idx, block, x, y, w, h):")
for p in pre_pos[:12]:
    print("   ", p)
print("  x==0 frac %.2f  y==0 frac %.2f  both %.2f" % (
    np.mean([p[2] == 0 for p in pre_pos]), np.mean([p[3] == 0 for p in pre_pos]),
    np.mean([p[2] == 0 and p[3] == 0 for p in pre_pos])))

print("\nfixed blocks: %d" % len(fix_dims))
ratio = [(f[2] * f[3] - f[4]) / f[4] for f in fix_dims]
print("  fixed w*h vs area_target rel diff: min %.4f med %.4f max %.4f" % (min(ratio), np.median(ratio), max(ratio)))
print("  aspect w/h: min %.2f med %.2f max %.2f" % tuple(
    f(np.array([f[2] / f[3] for f in fix_dims])) for f in (np.min, np.median, np.max)))

print("\nMIB groups (size>1): %d" % len(mib_spread))
if mib_spread:
    sp = np.array([m[4] for m in mib_spread])
    print("  area spread within group: med %.3f max %.3f  (frac >2%%: %.2f)" % (
        np.median(sp), sp.max(), np.mean(sp > 0.02)))
    print("  sizes:", sorted({m[1] for m in mib_spread}))

print("\ncluster groups: %d" % len(clus_sizes))
cs = np.array([c[2] for c in clus_sizes])
print("  sizes: min %d med %d max %d ; total blocks in clusters per case med %.0f" % (
    cs.min(), np.median(cs), cs.max(),
    np.median([sum(c[2] for c in clus_sizes if c[0] == idx) for idx in range(len(ds))])))

bm = np.array(bmask)
uniq, cnt = np.unique(bm, return_counts=True)
print("\nboundary codes:", dict(zip(uniq.tolist(), cnt.tolist())))
