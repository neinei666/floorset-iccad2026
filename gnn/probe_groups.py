"""Why do MIB / cluster constraints still fail? Row placement and area equality."""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys
from collections import defaultdict

sys.path.insert(0, str(_PROJ / "work" / "gnn"))
import numpy as np
import common as C
import place as PL

C.bootstrap()
from iccad2026_evaluate import ContestEvaluator

ev = ContestEvaluator(str(C.ROOT), verbose=False)
ev._load_dataset()
ds = ev.dataset

mib_groups = mib_viol = mib_split_row = mib_uneq_area = mib_pre = 0
clu_groups = clu_viol = clu_split_row = 0

for idx in range(100):
    inputs, labels = ds[idx]["input"], ds[idx]["label"]
    area_t, b2b, p2b, pins, constraints = inputs
    n = C.block_count(area_t)
    baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    cons = np.array(constraints)[:n]
    area = np.asarray(area_t[:n], float)
    w, h, x, y = C.rects_from_polys(labels[0], n)
    gp, gm = C.sp_from_rects(x, y, w, h)
    pre = cons[:, 1] != 0
    wl = np.array([tp[i][2] for i in range(n)])
    hl = np.array([tp[i][3] for i in range(n)])
    pre_xy = {i: (tp[i][0], tp[i][1]) for i in range(n) if pre[i]}
    pos = PL.place(gp, gm, area, cons, wl, hl, pre_xy, b2b=b2b, p2b=p2b, pins=pins, lam=1.0)
    WD = np.array([p[2] for p in pos])
    HT = np.array([p[3] for p in pos])
    Y = np.array([p[1] for p in pos])
    mib = cons[:, 2].astype(int)
    clu = cons[:, 3].astype(int)

    for g in set(mib.tolist()):
        if g <= 0:
            continue
        mem = [i for i in range(n) if mib[i] == g]
        if len(mem) < 2:
            continue
        mib_groups += 1
        ref = mem[0]
        same = sum(1 for j in mem[1:]
                   if abs(WD[j] - WD[ref]) < 1e-6 and abs(HT[j] - HT[ref]) < 1e-6)
        mib_viol += (len(mem) - 1) - same
        rows = {round(Y[i], 6) for i in mem}
        if len(rows) > 1:
            mib_split_row += 1
        a0 = area[ref]
        if any(abs(area[i] - a0) / a0 > 0.01 for i in mem):
            mib_uneq_area += 1
        if any(pre[i] for i in mem):
            mib_pre += 1

    for g in set(clu.tolist()):
        if g <= 0:
            continue
        mem = [i for i in range(n) if clu[i] == g]
        if len(mem) < 2:
            continue
        clu_groups += 1
        rows = {round(Y[i], 6) for i in mem}
        if len(rows) > 1:
            clu_split_row += 1

print("MIB   groups %d  violations %d" % (mib_groups, mib_viol))
print("      groups split across rows: %d (%.0f%%)" % (mib_split_row, 100.0 * mib_split_row / max(mib_groups, 1)))
print("      groups with unequal member areas: %d" % mib_uneq_area)
print("      groups containing a preplaced member: %d" % mib_pre)
print("cluster groups %d  groups split across rows: %d (%.0f%%)"
      % (clu_groups, clu_split_row, 100.0 * clu_split_row / max(clu_groups, 1)))
