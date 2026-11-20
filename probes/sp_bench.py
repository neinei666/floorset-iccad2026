"""Sequence-Pair decoder benchmark on the 100 validation cases.

Answers:
  1. decode speed (naive O(n^2) vs Fenwick O(n log n))
  2. packing density / HPWL gap for random SP and spectral SP
  3. how much room is there for SA to climb
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
import time
import math
import random

import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest


# ---------------------------------------------------------------- decoders
def decode_sp(gp, gm, w, h):
    """Naive O(n^2). gp is the topological order for both constraint graphs."""
    n = len(gp)
    pm = [0] * n
    for k, b in enumerate(gm):
        pm[b] = k
    x = [0.0] * n
    y = [0.0] * n
    for k in range(n):
        j = gp[k]
        pmj = pm[j]
        bx = 0.0
        by = 0.0
        for kk in range(k):
            i = gp[kk]
            if pm[i] < pmj:
                v = x[i] + w[i]
                if v > bx:
                    bx = v
            else:
                v = y[i] + h[i]
                if v > by:
                    by = v
        x[j] = bx
        y[j] = by
    return x, y


def decode_sp_fast(gp, gm, w, h):
    """O(n log n): 2D dominance max via two Fenwick trees (max-prefix)."""
    n = len(gp)
    pm = [0] * n
    for k, b in enumerate(gm):
        pm[b] = k
    tx = [0.0] * (n + 1)
    ty = [0.0] * (n + 1)
    x = [0.0] * n
    y = [0.0] * n
    for j in gp:
        p = pm[j]
        bx = 0.0
        i = p
        while i > 0:
            t = tx[i]
            if t > bx:
                bx = t
            i -= i & (-i)
        q = n - 1 - p
        by = 0.0
        i = q
        while i > 0:
            t = ty[i]
            if t > by:
                by = t
            i -= i & (-i)
        x[j] = bx
        y[j] = by
        v = bx + w[j]
        i = p + 1
        while i <= n:
            if v > tx[i]:
                tx[i] = v
            i += i & (-i)
        v = by + h[j]
        i = q + 1
        while i <= n:
            if v > ty[i]:
                ty[i] = v
            i += i & (-i)
    return x, y


# ---------------------------------------------------------------- helpers
def bbox(x, y, w, h):
    return max(x[i] + w[i] for i in range(len(x))), max(y[i] + h[i] for i in range(len(y)))


def overlap_count(x, y, w, h):
    n = len(x)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            ox = min(x[i] + w[i], x[j] + w[j]) - max(x[i], x[j])
            oy = min(y[i] + h[i], y[j] + h[j]) - max(y[i], y[j])
            if ox > 1e-7 and oy > 1e-7:
                c += 1
    return c


def hpwl(x, y, w, h, b2b, p2b, pins, n):
    cx = [x[i] + w[i] / 2 for i in range(n)]
    cy = [y[i] + h[i] / 2 for i in range(n)]
    tot = 0.0
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= i < n and 0 <= j < n:
            tot += wt * (abs(cx[i] - cx[j]) + abs(cy[i] - cy[j]))
    for e in p2b:
        pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
        if pi >= 0 and 0 <= bi < n:
            tot += wt * (abs(cx[bi] - float(pins[pi][0])) + abs(cy[bi] - float(pins[pi][1])))
    return tot


def spectral_orders(n, b2b):
    W = np.zeros((n, n))
    for e in b2b:
        i, j, wt = int(e[0]), int(e[1]), float(e[2])
        if 0 <= i < n and 0 <= j < n and i != j:
            W[i, j] += wt
            W[j, i] += wt
    d = W.sum(1)
    L = np.diag(d) - W
    if n <= 3:
        idx = list(range(n))
        return idx, idx[::-1]
    vals, vecs = np.linalg.eigh(L)
    v2 = vecs[:, 1]
    v3 = vecs[:, 2]
    return list(np.argsort(v2)), list(np.argsort(v3))


def main():
    ds = FloorplanDatasetLiteTest("../")
    rows = []
    t_slow, t_fast, mismatch = [], [], 0
    for idx in range(len(ds)):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        total_area = float(area[:n].sum())
        base_area = float(metrics[0])
        base_hpwl = float(metrics[-2]) + float(metrics[-1])
        sq = [math.sqrt(float(a)) for a in area[:n]]

        gp, gm = spectral_orders(n, b2b)

        t0 = time.perf_counter()
        x1, y1 = decode_sp(gp, gm, sq, sq)
        t_slow.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        x2, y2 = decode_sp_fast(gp, gm, sq, sq)
        t_fast.append(time.perf_counter() - t0)
        if max(abs(a - b) for a, b in zip(x1, x2)) > 1e-9 or max(abs(a - b) for a, b in zip(y1, y2)) > 1e-9:
            mismatch += 1

        W, H = bbox(x2, y2, sq, sq)
        spec = dict(dens=total_area / (W * H), gap=(hpwl(x2, y2, sq, sq, b2b, p2b, pins, n) - base_hpwl) / base_hpwl,
                    bboxr=(W * H) / base_area, ov=overlap_count(x2, y2, sq, sq))

        rng = random.Random(idx)
        rr = []
        for _ in range(3):
            g1 = list(range(n)); g2 = list(range(n))
            rng.shuffle(g1); rng.shuffle(g2)
            xr, yr = decode_sp_fast(g1, g2, sq, sq)
            Wr, Hr = bbox(xr, yr, sq, sq)
            rr.append((total_area / (Wr * Hr),
                       (hpwl(xr, yr, sq, sq, b2b, p2b, pins, n) - base_hpwl) / base_hpwl))
        rows.append(dict(idx=idx, n=n, **{f"spec_{k}": v for k, v in spec.items()},
                         rand_dens=float(np.mean([r[0] for r in rr])),
                         rand_gap=float(np.mean([r[1] for r in rr]))))

    import statistics as st
    def col(k):
        return [r[k] for r in rows]
    print("== decode speed (n = 21..120) ==")
    print("  naive O(n^2): med %.3f ms   p90 %.3f ms   max %.3f ms" % (
        1e3 * st.median(t_slow), 1e3 * np.percentile(t_slow, 90), 1e3 * max(t_slow)))
    print("  fenwick      : med %.3f ms   p90 %.3f ms   max %.3f ms" % (
        1e3 * st.median(t_fast), 1e3 * np.percentile(t_fast, 90), 1e3 * max(t_fast)))
    print("  speedup %.1fx   mismatches %d/100" % (
        st.median(t_slow) / st.median(t_fast), mismatch))
    print("== spectral-initialised SP (square blocks) ==")
    print("  density : med %.3f  min %.3f  max %.3f" % (st.median(col("spec_dens")), min(col("spec_dens")), max(col("spec_dens"))))
    print("  hpwl gap: med %+.3f  min %+.3f  max %+.3f" % (st.median(col("spec_gap")), min(col("spec_gap")), max(col("spec_gap"))))
    print("  bbox/base: med %.2f  overlaps: %d cases" % (st.median(col("spec_bboxr")), sum(1 for r in rows if r["spec_ov"] > 0)))
    print("== random SP ==")
    print("  density : med %.3f" % st.median(col("rand_dens")))
    print("  hpwl gap: med %+.3f" % st.median(col("rand_gap")))

    with open(str(_PROJ / "work" / "sp_bench.csv"), "w") as f:
        f.write("idx,n,spec_density,spec_hpwl_gap,spec_bbox_ratio,rand_density,rand_hpwl_gap\n")
        for r in rows:
            f.write("%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n" % (
                r["idx"], r["n"], r["spec_dens"], r["spec_gap"], r["spec_bboxr"],
                r["rand_dens"], r["rand_gap"]))
    print("wrote sp_bench.csv")


if __name__ == "__main__":
    main()
