"""Which boundary bits survive in a *free decode*, and which only the row fill gets?

The left / bottom conditions are "x=0" / "y=0", i.e. a minimum, and a minimum is
decided purely by the sequence pair (x_b = 0 <=> F_b empty).  The right / top
conditions are a *supremum*: they need the block to be the one that reaches
furthest, which depends on the block widths -- so they are NOT enforced by the
sequence pair alone.  This probe checks that claim bit by bit on the same
sequence pair, once decoded freely and once legalised into rows.

Usage:  python work/gnn/probe_boundary2.py
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(_PROJ / "work" / "gnn"))
from collections import Counter

import numpy as np
import torch
import common as C
import place as PL

C.bootstrap()
from iccad2026_evaluate import ContestEvaluator
from sp import decode_sp

ev = ContestEvaluator(str(C.ROOT), verbose=False)
ev._load_dataset()
ds = ev.dataset

names = {1: "left", 2: "right", 4: "top", 8: "bottom", 5: "top-left",
         6: "top-right", 9: "bottom-left", 10: "bottom-right"}
policies = ("decode", "rows")
tot = {p: Counter() for p in policies}
bad = {p: Counter() for p in policies}

for idx in range(100):
    inputs, labels = ds[idx]["input"], ds[idx]["label"]
    area_t, b2b, p2b, pins, constraints = inputs
    n = C.block_count(area_t)
    baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    cons = np.asarray(constraints)[:n]
    area = np.asarray(area_t[:n], float)
    w, h, x, y = C.rects_from_polys(labels[0], n)
    gp, gm = C.sp_from_rects(x, y, w, h)
    pre = cons[:, 1] != 0
    fix = cons[:, 0] != 0
    wl = np.array([tp[i][2] for i in range(n)])
    hl = np.array([tp[i][3] for i in range(n)])
    pre_xy = {i: (tp[i][0], tp[i][1]) for i in range(n) if pre[i]}

    pos_rows = PL.place(gp, gm, area, cons, wl, hl, pre_xy,
                        b2b=b2b, p2b=p2b, pins=pins, lam=3.0)
    ws = np.sqrt(area); hs = ws.copy()
    for i in range(n):
        if (fix[i] or pre[i]) and wl[i] > 0:
            ws[i], hs[i] = wl[i], hl[i]
    xx, yy = decode_sp(gp, gm, list(ws), list(hs))
    pos_dec = [[float(xx[i]), float(yy[i]), float(ws[i]), float(hs[i])] for i in range(n)]

    bnd = cons[:, 4].astype(int)
    for p, pos in (("decode", pos_dec), ("rows", pos_rows)):
        P = np.array(pos)
        X = P[:, 0]; Y = P[:, 1]; WD = P[:, 2]; HT = P[:, 3]
        x0, y0 = X.min(), Y.min()
        x1, y1 = (X + WD).max(), (Y + HT).max()
        for i in range(n):
            b = int(bnd[i])
            if not b:
                continue
            tot[p][b] += 1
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
                bad[p][b] += 1

print("%-13s %6s %14s %14s" % ("code", "count", "free decode", "row fill"))
for b in sorted(tot["decode"]):
    c = tot["decode"][b]
    print("%-13s %6d %13.1f%% %13.1f%%" % (
        names.get(b, str(b)), c, 100.0 * bad["decode"][b] / c, 100.0 * bad["rows"][b] / c))
for p in policies:
    s, t = sum(bad[p].values()), sum(tot[p].values())
    print("%-9s total violations %5d / %5d = %5.1f%%" % (p, s, t, 100.0 * s / t))
