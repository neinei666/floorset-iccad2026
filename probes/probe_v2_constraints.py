"""What do clusters / MIB groups look like w.r.t. other constraints?"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
from collections import Counter

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")
stats = Counter()
clus_rows = []
mib_rows = []
for idx in range(len(ds)):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    n = int((area != -1).sum())
    fixed = cons[:n, 0].numpy() != 0
    pre = cons[:n, 1].numpy() != 0
    mib = cons[:n, 2].numpy()
    clus = cons[:n, 3].numpy()
    bnd = cons[:n, 4].numpy()

    for g in range(1, int(clus.max()) + 1):
        sel = np.where(clus == g)[0]
        if len(sel) <= 1:
            stats["cluster_size1"] += 1
            continue
        nf = int(fixed[sel].sum())
        np_ = int(pre[sel].sum())
        nb = int((bnd[sel] != 0).sum())
        stats["clusters"] += 1
        stats["cluster_with_fixed"] += nf > 0
        stats["cluster_with_pre"] += np_ > 0
        stats["cluster_with_boundary"] += nb > 0
        clus_rows.append((idx, len(sel), nf, np_, nb))

    for g in range(1, int(mib.max()) + 1):
        sel = np.where(mib == g)[0]
        if len(sel) <= 1:
            continue
        nf = int(fixed[sel].sum())
        np_ = int(pre[sel].sum())
        nb = int((bnd[sel] != 0).sum())
        stats["mib_groups"] += 1
        stats["mib_with_fixed"] += nf > 0
        stats["mib_with_pre"] += np_ > 0
        stats["mib_with_boundary"] += nb > 0
        mib_rows.append((idx, len(sel), nf, np_, nb))

print("counts:", dict(stats))
print("\nclusters (idx, size, n_fixed, n_pre, n_boundary) — first 15:")
for r in clus_rows[:15]:
    print("  ", r)
print("\ncluster with preplaced:", [r for r in clus_rows if r[3] > 0][:10])
print("cluster with fixed:", len([r for r in clus_rows if r[2] > 0]), "/", len(clus_rows))
print("\nmib (idx, size, n_fixed, n_pre, n_boundary) — first 10:")
for r in mib_rows[:10]:
    print("  ", r)

# boundary demand vs row capacity
print("\nboundary demand per case (need_left, need_right, need_top, need_bottom, corners):")
for idx in (0, 50, 99):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    n = int((area != -1).sum())
    b = cons[:n, 4].numpy().astype(int)
    left = sum(1 for v in b if v & 1)
    right = sum(1 for v in b if v & 2)
    top = sum(1 for v in b if v & 4)
    bottom = sum(1 for v in b if v & 8)
    corner = sum(1 for v in b if bin(v).count("1") == 2)
    print(f"  idx {idx:>3} n={n:>3}: left={left} right={right} top={top} bottom={bottom} corners={corner}")
