"""How reliable is the analytic (quadratic) placement for deriving an ordering?

1. sign agreement of (c_i - c_j) between analytic and ground truth, per axis
2. pairwise order agreement (Kendall tau) per axis
3. if we turn each pair into "left of" when |dx|>|dy| and "below" otherwise,
   does that relation contain cycles?  (an SP needs a consistent order)
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")


def quadratic(n, b2b, p2b, pins, c_pre, px, py):
    free = [i for i in range(n) if not c_pre[i]]
    idx = {b: k for k, b in enumerate(free)}
    m = len(free)
    cx = [0.0] * n
    cy = [0.0] * n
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


def cycles(order_rel, n):
    """order_rel[i] = set of j such that i must come before j."""
    state = [0] * n  # 0 unvisited, 1 in stack, 2 done

    def dfs(u):
        state[u] = 1
        for v in order_rel[u]:
            if state[v] == 1:
                return True
            if state[v] == 0 and dfs(v):
                return True
        state[u] = 2
        return False

    for u in range(n):
        if state[u] == 0 and dfs(u):
            return True
    return False


agree_x, agree_y, cyc, tau_x, tau_y = [], [], 0, [], []
for idx in range(0, 100, 3):
    area, b2b, p2b, pins, cons = ds[idx]["input"]
    polys, metrics = ds[idx]["label"]
    n = int((area != -1).sum())
    gx = np.zeros(n); gy = np.zeros(n)
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        gx[i] = (v[:, 0].min() + v[:, 0].max()) / 2
        gy[i] = (v[:, 1].min() + v[:, 1].max()) / 2
    c_pre = cons[:n, 1].numpy() != 0
    px = [float(v) for v in np.zeros(n)]
    py = [float(v) for v in np.zeros(n)]
    for i in range(n):
        if c_pre[i]:
            v = polys[i][polys[i][:, 0] != -1]
            px[i] = (v[:, 0].min() + v[:, 0].max()) / 2
            py[i] = (v[:, 1].min() + v[:, 1].max()) / 2
    cx, cy = quadratic(n, b2b, p2b, pins, c_pre, px, py)
    cx = np.array(cx); cy = np.array(cy)

    rel = [set() for _ in range(n)]
    okx = oky = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = cx[i] - cx[j], cy[i] - cy[j]
            gdx, gdy = gx[i] - gx[j], gy[i] - gy[j]
            tot += 1
            if abs(dx) > 1e-9 and abs(gdx) > 1e-9 and np.sign(dx) == np.sign(gdx):
                okx += 1
            if abs(dy) > 1e-9 and abs(gdy) > 1e-9 and np.sign(dy) == np.sign(gdy):
                oky += 1
            # naive direction choice: dominant axis decides
            if abs(dx) >= abs(dy):
                if dx > 0:
                    rel[j].add(i)   # j left of i
                else:
                    rel[i].add(j)
            else:
                if dy > 0:
                    rel[j].add(i)   # j below i
                else:
                    rel[i].add(j)
    agree_x.append(okx / tot)
    agree_y.append(oky / tot)
    cyc += cycles(rel, n)

print(f"cases: {len(agree_x)}")
print(f"sign agreement x: med {np.median(agree_x):.3f}  min {min(agree_x):.3f}")
print(f"sign agreement y: med {np.median(agree_y):.3f}  min {min(agree_y):.3f}")
print(f"naive per-pair direction assignment has a cycle in {cyc}/{len(agree_x)} cases")
