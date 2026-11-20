"""Where does the remaining area gap come from: pins, fixed-shape rows, or rows?"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(_PROJ / "work" / "gnn"))
import numpy as np
import common as C
import place as PL

C.bootstrap()
from iccad2026_evaluate import ContestEvaluator

ev = ContestEvaluator(str(C.ROOT), verbose=False)
ev._load_dataset()
ds = ev.dataset

rows = []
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
    fix = cons[:, 0] != 0
    wl = np.array([tp[i][2] for i in range(n)])
    hl = np.array([tp[i][3] for i in range(n)])
    pre_xy = {i: (tp[i][0], tp[i][1]) for i in range(n) if pre[i]}
    for tag in ("full", "nopins"):
        cc = cons if tag == "full" else cons.copy()
        px = pre_xy
        if tag == "nopins":
            cc[:, 1] = 0
            px = {}
        pos = PL.place(gp, gm, area, cc, wl, hl, px, b2b=b2b, p2b=p2b, pins=pins, lam=1.0)
        X = np.array([p[0] for p in pos]); Y = np.array([p[1] for p in pos])
        WD = np.array([p[2] for p in pos]); HT = np.array([p[3] for p in pos])
        box = (X + WD).max() * (Y + HT).max()
        if tag == "full":
            bb_full = box
        else:
            bb_np = box
    A = float(area.sum())
    rows.append((bb_full / baseline["area_baseline"], bb_np / baseline["area_baseline"],
                 bb_full / A, bb_np / A, float(area[fix | pre].sum()) / A,
                 float(area[pre].sum()) / A))

r = np.array(rows)
print("median bbox/GTbbox  with pins %.3f   without pins %.3f" % (np.median(r[:, 0]), np.median(r[:, 1])))
print("median bbox/sumarea with pins %.3f   without pins %.3f" % (np.median(r[:, 2]), np.median(r[:, 3])))
print("median fixed+pre area fraction %.3f   preplaced only %.3f" % (np.median(r[:, 4]), np.median(r[:, 5])))
print("implied GT density (sumarea/GTbbox) %.3f" % np.median(1.0 / (r[:, 0] / r[:, 2])))
