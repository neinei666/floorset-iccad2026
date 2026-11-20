"""Can a fixed SP topology be made dense by optimising block shapes?

Shapes are free in this contest (only w*h must equal the area target), so the
question is whether SP + shape coordinate-descent can close the density gap that
square blocks leave behind.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys
import math
import time

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest
from sp_bench import decode_sp_fast, bbox, hpwl, spectral_orders


def shape_cd(gp, gm, areas, w0, h0, sweeps=3, factors=(0.85, 0.92, 1.08, 1.18)):
    n = len(areas)
    w = list(w0)
    h = list(h0)
    x, y = decode_sp_fast(gp, gm, w, h)
    W, H = bbox(x, y, w, h)
    best = W * H
    for _ in range(sweeps):
        changed = False
        for i in range(n):
            cw, ch = w[i], h[i]
            bv, bw, bh = best, cw, ch
            for f in factors:
                w[i] = cw * f
                h[i] = areas[i] / w[i]
                xx, yy = decode_sp_fast(gp, gm, w, h)
                WW, HH = bbox(xx, yy, w, h)
                v = WW * HH
                if v < bv - 1e-9:
                    bv, bw, bh = v, w[i], h[i]
            w[i], h[i] = bw, bh
            if (bw, bh) != (cw, ch):
                best = bv
                changed = True
        if not changed:
            break
    x, y = decode_sp_fast(gp, gm, w, h)
    W, H = bbox(x, y, w, h)
    return w, h, x, y, W, H


def main():
    ds = FloorplanDatasetLiteTest("../")
    print(f"{'idx':>3} {'n':>3} {'dens0':>6} {'dens1':>6} {'gap0':>7} {'gap1':>7} {'ms':>6}")
    for idx in range(0, 100, 5):
        s = ds[idx]
        area, b2b, p2b, pins, cons = s["input"]
        polys, metrics = s["label"]
        n = int((area != -1).sum())
        a = [float(v) for v in area[:n]]
        total = sum(a)
        base_hpwl = float(metrics[-2]) + float(metrics[-1])
        gp, gm = spectral_orders(n, b2b)
        sq = [math.sqrt(v) for v in a]
        t0 = time.perf_counter()
        x0, y0 = decode_sp_fast(gp, gm, sq, sq)
        W0, H0 = bbox(x0, y0, sq, sq)
        g0 = (hpwl(x0, y0, sq, sq, b2b, p2b, pins, n) - base_hpwl) / base_hpwl
        w, h, x, y, W, H = shape_cd(gp, gm, a, sq, sq, sweeps=3)
        dt = (time.perf_counter() - t0) * 1000
        g1 = (hpwl(x, y, w, h, b2b, p2b, pins, n) - base_hpwl) / base_hpwl
        print(f"{idx:>3} {n:>3} {total/(W0*H0):>6.2f} {total/(W*H):>6.2f} {g0:>+7.2f} {g1:>+7.2f} {dt:>6.0f}")


if __name__ == "__main__":
    main()
