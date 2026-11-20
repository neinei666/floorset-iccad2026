"""Which boundary bits actually fail in the Stage-2 layouts?"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys
from collections import Counter

sys.path.insert(0, str(_PROJ / "work" / "gnn"))
import numpy as np
import torch
import common as C
import place as PL
import spbuild as SB

C.bootstrap()
from iccad2026_evaluate import ContestEvaluator

ev = ContestEvaluator(str(C.ROOT), verbose=False)
ev._load_dataset()
ds = ev.dataset

names = {1: "left", 2: "right", 4: "top", 8: "bottom",
         5: "top-left", 6: "top-right", 9: "bottom-left", 10: "bottom-right",
         12: "top+bottom", 3: "left+right", 15: "all"}
tot = Counter()
bad = Counter()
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
    pos = PL.place(gp, gm, area, cons, wl, hl, pre_xy,
                   b2b=b2b, p2b=p2b, pins=pins, lam=1.0)
    X = np.array([p[0] for p in pos]); Y = np.array([p[1] for p in pos])
    WD = np.array([p[2] for p in pos]); HT = np.array([p[3] for p in pos])
    x0, y0 = X.min(), Y.min()
    x1, y1 = (X + WD).max(), (Y + HT).max()
    bnd = cons[:, 4].astype(int)
    for i in range(n):
        b = int(bnd[i])
        if not b:
            continue
        tot[b] += 1
        ok = True
        if b & 1:
            ok = ok and x0 >= X[i] - 1e-6
        if b & 2:
            ok = ok and x1 <= X[i] + WD[i] + 1e-6
        if b & 8:
            ok = ok and y0 >= Y[i] - 1e-6
        if b & 4:
            ok = ok and y1 <= Y[i] + HT[i] + 1e-6
        if not ok:
            bad[b] += 1

print("code        count  bad   rate")
for b in sorted(tot):
    print("%-12s %5d %5d  %5.1f%%" % (names.get(b, str(b)), tot[b], bad[b],
                                      100.0 * bad[b] / tot[b]))
print("total        %5d %5d  %5.1f%%" % (sum(tot.values()), sum(bad.values()),
                                         100.0 * sum(bad.values()) / max(sum(tot.values()), 1)))
