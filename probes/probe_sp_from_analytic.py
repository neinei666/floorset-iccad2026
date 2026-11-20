"""Build a Sequence Pair from the analytic centres and decode it back.

For every pair the dominant axis decides the relation:
    |dx| >= |dy|  ->  left/right
    otherwise     ->  below/above
Then
    Gamma+ = topological order of all "before" edges
    Gamma- = topological order of (left edges) + (reversed below edges)
Decode with the Fenwick decoder and compare with the analytic centres.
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


def quadratic(n, b2b, p2b, pins, c_pre, px, py):
    free = [i for i in range(n) if not c_pre[i]]
    idx = {b: k for k, b in enumerate(free)}
    m = len(free)
    cx = [0.0] * n; cy = [0.0] * n
    for i in range(n):
        if c_pre[i]:
            cx[i], cy[i] = px[i], py[i]
    if m == 0:
        return cx, cy
    L = np.zeros((m, m)); bx = np.zeros(m); by = np.zeros(m)
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if i < 0 or j < 0:
            continue
        if i in idx and j in idx:
            p, q = idx[i], idx[j]
            L[p, p] += wt; L[q, q] += wt; L[p, q] -= wt; L[q, p] -= wt
        elif i in idx and c_pre[j]:
            p = idx[i]; L[p, p] += wt; bx[p] += wt * cx[j]; by[p] += wt * cy[j]
        elif j in idx and c_pre[i]:
            p = idx[j]; L[p, p] += wt; bx[p] += wt * cx[i]; by[p] += wt * cy[i]
    for e in p2b:
        pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
        if bi in idx and 0 <= pi < len(pins):
            p = idx[bi]; L[p, p] += wt
            bx[p] += wt * float(pins[pi][0]); by[p] += wt * float(pins[pi][1])
    L += np.eye(m) * 1e-6
    sx = np.linalg.solve(L, bx); sy = np.linalg.solve(L, by)
    for b, k in idx.items():
        cx[b] = float(sx[k]); cy[b] = float(sy[k])
    return cx, cy


def hpwl(pos, b2b, p2b, pins, n):
    tot = 0.0
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= i < n and 0 <= j < n:
            tot += wt * (abs(pos[i][0] - pos[j][0]) + abs(pos[i][1] - pos[j][1]))
    for e in p2b:
        pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= bi < n and 0 <= pi < len(pins):
            tot += wt * (abs(pos[bi][0] - float(pins[pi][0])) + abs(pos[bi][1] - float(pins[pi][1])))
    return tot


ds = FloorplanDatasetLiteTest("../")
rows = []
for idx in range(0, 100, 7):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    c_pre = cons[:n, 1].numpy() != 0
    px = [0.0] * n; py = [0.0] * n
    for i in range(n):
        if c_pre[i]:
            v = polys[i][polys[i][:, 0] != -1]
            px[i] = (v[:, 0].min() + v[:, 0].max()) / 2
            py[i] = (v[:, 1].min() + v[:, 1].max()) / 2
    cx, cy = quadratic(n, b2b, p2b, pins, c_pre, px, py)

    before, gm_edges = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = cx[i] - cx[j], cy[i] - cy[j]
            if abs(dx) >= abs(dy):
                a, b = (j, i) if dx > 0 else (i, j)
                before.append((a, b)); gm_edges.append((a, b))
            else:
                a, b = (j, i) if dy > 0 else (i, j)
                before.append((a, b)); gm_edges.append((b, a))
    gp = topo(n, before)
    gm = topo(n, gm_edges)
    if gp is None or gm is None:
        rows.append((idx, n, None))
        continue
    w = [math.sqrt(float(area[i])) for i in range(n)]
    x, y = decode_sp(gp, gm, w, w)
    W, H = bbox(x, y, w, w)
    dens = sum(a * a for a in w) / (W * H)
    pos = [(x[i] + w[i] / 2, y[i] + w[i] / 2) for i in range(n)]
    base = float(metrics[6]) + float(metrics[7])
    gap = (hpwl(pos, b2b, p2b, pins, n) - base) / base
    rows.append((idx, n, dens, gap))

print(f"{'idx':>3} {'n':>3} {'density':>8} {'hpwl_gap':>9}")
for r in rows:
    if r[2] is None:
        print(f"{r[0]:>3} {r[1]:>3}   cycle!")
    else:
        print(f"{r[0]:>3} {r[1]:>3} {r[2]:>8.3f} {r[3]:>+9.3f}")
ok = [r for r in rows if r[2] is not None]
print("cycle cases:", len(rows) - len(ok))
if ok:
    print("median density %.3f  median hpwl gap %+.3f" % (
        np.median([r[2] for r in ok]), np.median([r[3] for r in ok])))
