"""Can we extract a *consistent* SP from a ground-truth layout?

H = pairs separated in x (i right edge <= j left edge), V = the same in y.
A pair can be in both (diagonal / corner touch).  Each pair must be assigned to
exactly one of them, otherwise Gamma- becomes contradictory.  We assign by the
larger separation and then check whether both graphs are acyclic.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
import math

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

sys.path.insert(0, str(_PROJ / "work"))
from sp import decode_sp, bbox  # noqa: E402


def topo(n, edges):
    indeg = [0] * n
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    stack = [i for i in range(n) if indeg[i] == 0]
    out = []
    while stack:
        u = stack.pop()
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return out if len(out) == n else None


ds = FloorplanDatasetLiteTest("../")
rows = []
for idx in range(0, 100, 12):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    x0 = np.zeros(n); y0 = np.zeros(n); w = np.zeros(n); h = np.zeros(n)
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        x0[i] = v[:, 0].min(); y0[i] = v[:, 1].min()
        w[i] = v[:, 0].max() - x0[i]; h[i] = v[:, 1].max() - y0[i]

    H, V = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dx = max(x0[j] - (x0[i] + w[i]), x0[i] - (x0[j] + w[j]))
            dy = max(y0[j] - (y0[i] + h[i]), y0[i] - (y0[j] + h[j]))
            if dx >= -1e-9 and dy >= -1e-9:
                # separated in both (or touching): pick one axis
                if dx >= dy:
                    H.append((i, j) if x0[i] < x0[j] else (j, i))
                else:
                    V.append((i, j) if y0[i] < y0[j] else (j, i))
            elif dx > 0:
                H.append((i, j) if x0[i] < x0[j] else (j, i))
            elif dy > 0:
                V.append((i, j) if y0[i] < y0[j] else (j, i))
    gp = topo(n, H + V)
    gm = topo(n, H + [(b, a) for (a, b) in V])
    if gp is None or gm is None:
        rows.append((idx, n, None, None, None))
        continue
    xx, yy = decode_sp(gp, gm, list(w), list(h))
    W, Hh = bbox(xx, yy, list(w), list(h))
    dens = float((w * h).sum()) / (W * Hh)
    err = max(max(abs(xx[i] - x0[i]) for i in range(n)),
              max(abs(yy[i] - y0[i]) for i in range(n)))
    rows.append((idx, n, dens, err, (W * Hh) / float(metrics[0])))

print(f"{'idx':>3} {'n':>3} {'density':>8} {'max_err':>8} {'area/GT':>8}")
for r in rows:
    if r[2] is None:
        print(f"{r[0]:>3} {r[1]:>3}    cycle")
    else:
        print(f"{r[0]:>3} {r[1]:>3} {r[2]:>8.3f} {r[3]:>8.1f} {r[4]:>8.3f}")
ok = [r for r in rows if r[2] is not None]
print("cycles:", len(rows) - len(ok), "/", len(rows))
if ok:
    print("median density %.3f, median area ratio %.3f" % (
        np.median([r[2] for r in ok]), np.median([r[4] for r in ok])))
