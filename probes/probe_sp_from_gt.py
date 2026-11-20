"""Does an SP derived from the *ground-truth rectangles* decode back to a dense layout?

If yes, the 0.40 density of the analytic-derived SP is a property of the chosen
per-pair relations (they are geometrically wrong for many pairs), not of SP itself.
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
for idx in range(0, 100, 9):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    x0 = np.zeros(n); y0 = np.zeros(n); w = np.zeros(n); h = np.zeros(n)
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        x0[i] = v[:, 0].min(); y0[i] = v[:, 1].min()
        w[i] = v[:, 0].max() - x0[i]; h[i] = v[:, 1].max() - y0[i]

    before, gm_edges = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dxg = max(x0[j] - (x0[i] + w[i]), x0[i] - (x0[j] + w[j]))
            dyg = max(y0[j] - (y0[i] + h[i]), y0[i] - (y0[j] + h[j]))
            if dxg > 1e-6 and dxg >= dyg:
                a, b = (i, j) if x0[i] < x0[j] else (j, i)
                before.append((a, b)); gm_edges.append((a, b))
            elif dyg > 1e-6:
                a, b = (i, j) if y0[i] < y0[j] else (j, i)
                before.append((a, b)); gm_edges.append((b, a))
    gp = topo(n, before)
    gm = topo(n, gm_edges)
    if gp is None or gm is None:
        rows.append((idx, n, None, None))
        continue
    xx, yy = decode_sp(gp, gm, list(w), list(h))
    W, H = bbox(xx, yy, list(w), list(h))
    dens = float((w * h).sum()) / (W * H)
    err = max(max(abs(xx[i] - x0[i]) for i in range(n)),
              max(abs(yy[i] - y0[i]) for i in range(n)))
    rows.append((idx, n, dens, err))

print(f"{'idx':>3} {'n':>3} {'density':>8} {'max_err':>8}")
for r in rows:
    if r[2] is None:
        print(f"{r[0]:>3} {r[1]:>3}   cycle")
    else:
        print(f"{r[0]:>3} {r[1]:>3} {r[2]:>8.3f} {r[3]:>8.1f}")
ok = [r for r in rows if r[2] is not None]
print("median density %.3f  (GT is ~0.97)" % np.median([r[2] for r in ok]))
print("exact reproductions (max_err < 1e-6): %d/%d" % (
    sum(1 for r in ok if r[3] < 1e-6), len(ok)))
