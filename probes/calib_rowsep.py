"""Quick calibration: how good is a waste-free 'row tiling' with a spectral order?

Ignores fixed/preplaced/grouping/boundary (so it is NOT feasible); it only measures
hpwl_gap and area_gap to see how much room there is on the quality term.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys, math
import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")


def weight_matrix(n, edges):
    Wm = np.zeros((n, n))
    for e in edges:
        i, j, w = int(e[0]), int(e[1]), float(e[2])
        if i < 0 or j < 0 or i >= n or j >= n or i == j:
            continue
        Wm[i, j] += w
        Wm[j, i] += w
    return Wm


def spectral_order(n, edges):
    Wm = weight_matrix(n, edges)
    d = Wm.sum(1)
    L = np.diag(d) - Wm
    # add tiny pin-based attraction later; for now Fiedler of block graph
    vals, vecs = np.linalg.eigh(L)
    fiedler = vecs[:, 1] if n > 1 else np.zeros(n)
    return np.argsort(fiedler)


def hpwl(pos, b2b, p2b, pins, n):
    tot = 0.0
    for e in b2b:
        i, j, w = int(e[0]), int(e[1]), float(e[2])
        if i < 0 or i >= n or j >= n:
            continue
        tot += w * (abs(pos[i][0] + pos[i][2] / 2 - pos[j][0] - pos[j][2] / 2)
                    + abs(pos[i][1] + pos[i][3] / 2 - pos[j][1] - pos[j][3] / 2))
    for e in p2b:
        pi, bi, w = int(e[0]), int(e[1]), float(e[2])
        if pi < 0 or bi >= n or pi >= len(pins):
            continue
        tot += w * (abs(pins[pi][0] - pos[bi][0] - pos[bi][2] / 2)
                    + abs(pins[pi][1] - pos[bi][1] - pos[bi][3] / 2))
    return tot


def bbox_area(pos):
    x0 = min(p[0] for p in pos); y0 = min(p[1] for p in pos)
    x1 = max(p[0] + p[2] for p in pos); y1 = max(p[1] + p[3] for p in pos)
    return (x1 - x0) * (y1 - y0)


def row_tiling(n, areas, order, aspect, nr):
    """All rows share width W; row r height = area(row)/W  => bbox = total area exactly."""
    total = float(areas.sum())
    W = math.sqrt(total * aspect)
    cum = np.cumsum(areas[order])
    bounds, prev = [0], 0
    for k in range(1, nr):
        idx = int(np.searchsorted(cum, total * k / nr, side="left"))
        idx = min(max(idx, prev + 1), n - (nr - k))
        bounds.append(idx)
        prev = idx
    bounds.append(n)
    groups = [order[bounds[k]:bounds[k + 1]] for k in range(nr)]
    pos = [None] * n
    y = 0.0
    for g in groups:
        h = float(areas[g].sum()) / W
        x = 0.0
        for bi in g:
            w = float(areas[bi]) / h
            pos[bi] = (x, y, w, h)
            x += w
        y += h
    return pos


def main():
    gaps_hpwl, gaps_area = [], []
    for idx in range(len(ds)):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        areas = area[:n].numpy().astype(float)
        base_area = float(metrics[0])
        base_hpwl = float(metrics[-2]) + float(metrics[-1])
        order = spectral_order(n, b2b)
        best = None
        for aspect in (0.5, 0.75, 1.0, 1.5, 2.0):
            for nr in (2, 3, 4, 5, 6, 8, 10):
                if nr > n:
                    continue
                pos = row_tiling(n, areas, order, aspect, nr)
                g = (hpwl(pos, b2b, p2b, pins, n) - base_hpwl) / base_hpwl
                a = (bbox_area(pos) - base_area) / base_area
                if best is None or g < best[0]:
                    best = (g, a, nr, aspect)
        gaps_hpwl.append(best[0]); gaps_area.append(best[1])
    gaps_hpwl = np.array(gaps_hpwl); gaps_area = np.array(gaps_area)
    print("HPWL gap  : med %.3f  mean %.3f  min %.3f  max %.3f" % (
        np.median(gaps_hpwl), gaps_hpwl.mean(), gaps_hpwl.min(), gaps_hpwl.max()))
    print("AREA gap  : med %.4f mean %.4f  max %.4f" % (
        np.median(gaps_area), gaps_area.mean(), gaps_area.max()))
    print("cost (V=0,R=1, median): %.3f" % (1 + 0.5 * max(0, np.median(gaps_hpwl))))
    print("cost (V=0,R=0.7, median): %.3f" % (0.7 * (1 + 0.5 * max(0, np.median(gaps_hpwl)))))
    print("worst-case hpwl gap: %.3f" % gaps_hpwl.max())


if __name__ == "__main__":
    main()
