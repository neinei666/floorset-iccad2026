"""How much freedom does a soft block's aspect ratio actually have?

The rulebook puts **no** bound on w/h for a soft block: the only requirement is
w*h = a within 1%, so any ratio with w = a/h is legal.  This probe measures the
three things that decide how to exploit that freedom:

1. Is the ground-truth layout a *slicing* (guillotine-cuttable) structure?  If it
   is, the exact shape curves of floorplan sizing apply and the shapes can be
   solved optimally instead of searched; if not, a local search is the tool.
2. What aspect ratios does the ground truth actually use, and does the optimiser
   find (nearly) the same ones?  Small spread => the data determines the ratio,
   which would make a learned predictor attractive.
3. How much objective do you lose by restricting the ratio to a narrow band
   around 1:1?  That is the "is it a small range or arbitrary" question.

Usage:  python work/gnn/probe_shape_space.py --cases 60
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import place as PL  # noqa: E402
import spbuild as SB  # noqa: E402
from probe_shapes import shape_descent  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import ContestEvaluator, evaluate_solution  # noqa: E402
from sp import decode_sp  # noqa: E402


def is_slicing(x, y, w, h):
    """Guillotine-cuttable?  Recursive full-span cut test."""
    rects = list(zip(x.tolist(), y.tolist(), w.tolist(), h.tolist()))

    def rec(idx):
        if len(idx) <= 1:
            return True
        xs0 = min(rects[i][0] for i in idx); xs1 = max(rects[i][0] + rects[i][2] for i in idx)
        ys0 = min(rects[i][1] for i in idx); ys1 = max(rects[i][1] + rects[i][3] for i in idx)
        cuts_x = sorted({rects[i][0] for i in idx} | {rects[i][0] + rects[i][2] for i in idx})
        for c in cuts_x:
            if not (xs0 < c < xs1):
                continue
            left = [i for i in idx if rects[i][0] + rects[i][2] <= c + 1e-9]
            right = [i for i in idx if rects[i][0] >= c - 1e-9]
            if len(left) + len(right) == len(idx) and left and right:
                return rec(left) and rec(right)
        cuts_y = sorted({rects[i][1] for i in idx} | {rects[i][1] + rects[i][3] for i in idx})
        for c in cuts_y:
            if not (ys0 < c < ys1):
                continue
            bot = [i for i in idx if rects[i][1] + rects[i][3] <= c + 1e-9]
            top = [i for i in idx if rects[i][1] >= c - 1e-9]
            if len(bot) + len(top) == len(idx) and bot and top:
                return rec(bot) and rec(top)
        return False

    return rec(list(range(len(rects))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=60)
    ap.add_argument("--lam", type=float, default=3.0)
    args = ap.parse_args()

    import features as F  # noqa: F401
    import infer as INF
    import model as M

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    ck = torch.load(C.GNN_DIR / "ckpt" / "gnn.pt", map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3))
    net.load_state_dict(ck["state"])
    net.eval()

    # ---------------- 1. slicing?  + 2. GT ratio spread -------------------
    n_slice = 0
    ratios_gt = []
    dev = []            # log2(r_opt / r_gt) on the GT sequence pair
    hit_clamp = 0
    n_soft_tot = 0

    BANDS = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 99.0]
    band_cost = {b: [] for b in BANDS}
    band_ns = []
    base_ratios = [0.25, 0.33, 0.45, 0.6, 0.75, 0.9, 1.0, 1.12, 1.3, 1.55, 1.9,
                   2.3, 2.8, 3.4, 4.2, 5.2, 6.5, 8.0, 10.0, 13.0, 16.0]

    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_t, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_t)
        baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        area = np.asarray(area_t[:n], float)
        cons = torch.as_tensor(np.asarray(constraints)[:n].astype(np.float64)).clone()
        consnp = cons.numpy()
        pre = consnp[:, 1] != 0
        fix = consnp[:, 0] != 0
        locked = pre | fix
        wl = np.array([tp[i][2] for i in range(n)])
        hl = np.array([tp[i][3] for i in range(n)])

        if is_slicing(x, y, w, h):
            n_slice += 1
        soft = ~locked
        ratios_gt.extend((w[soft] / np.maximum(h[soft], 1e-9)).tolist())

        sp = C.sp_from_rects(x, y, w, h)
        if sp is None:
            continue
        gp, gm = sp
        bnet, pnet = PL._prep_net(b2b, p2b, pins)
        wsum = float(np.asarray(b2b)[:, 2].sum()) if len(b2b) else 1.0
        A_est = float(area.sum()) / 0.96

        # full-band optimum on the GT sequence pair
        w2, h2, X, Y, _ = shape_descent(gp, gm, area, locked, wl, hl, bnet, pnet,
                                        wsum, A_est, lam=args.lam, sweeps=4,
                                        ratios=base_ratios)
        r_opt = w2 / np.maximum(h2, 1e-9)
        r_gt = w / np.maximum(h, 1e-9)
        for i in np.nonzero(soft)[0]:
            dev.append(math.log2(max(r_opt[i], 1e-9) / max(r_gt[i], 1e-9)))
            n_soft_tot += 1
            if r_opt[i] < 0.26 or r_opt[i] > 15.5:
                hit_clamp += 1

        def run(w_, h_, X_, Y_):
            pos = [[float(X_[i]), float(Y_[i]), float(w_[i]), float(h_[i])] for i in range(n)]
            ce = cons.clone(); ce[:, 1] = 0
            m = evaluate_solution({"positions": pos, "runtime": 0.02}, baseline, ce,
                                  b2b, p2b, pins, area_t, tp, median_runtime=0.02)
            return m

        for b in BANDS:
            rs = [r for r in base_ratios if 1.0 / b - 1e-9 <= r <= b + 1e-9]
            if 1.0 not in rs:
                rs.append(1.0)
            ws_, hs_, X_, Y_, _ = shape_descent(gp, gm, area, locked, wl, hl, bnet,
                                                pnet, wsum, A_est, lam=args.lam,
                                                sweeps=3, ratios=rs)
            m = run(ws_, hs_, X_, Y_)
            band_cost[b].append(m.cost)
        band_ns.append(n)
        if idx % 10 == 0:
            print(f"  case {idx:>3} n={n:>3}", flush=True)

    print()
    print("1) GT layout is guillotine-cuttable (slicing):",
          f"{n_slice}/{min(args.cases, len(ds))}")
    lg = np.log2(np.array(ratios_gt))
    print(f"\n2) GT soft-block aspect ratio w/h   (n={len(lg)} blocks)")
    for q in (5, 25, 50, 75, 95):
        print(f"     p{q:<3d} {2**np.percentile(lg, q):6.2f}")
    print(f"     ratio within [0.5,2] : {100*np.mean(np.abs(lg) <= 1):.0f}%"
          f"   within [1/3,3] : {100*np.mean(np.abs(lg) <= math.log2(3)):.0f}%"
          f"   beyond 4x : {100*np.mean(np.abs(lg) > 2):.0f}%")
    d = np.array(dev)
    print(f"\n   optimiser vs GT ratio, log2(r_opt/r_gt)  (n={len(d)})")
    for q in (5, 25, 50, 75, 95):
        print(f"     p{q:<3d} {2**np.percentile(d, q):6.2f}x")
    print(f"     within +/-10%: {100*np.mean(np.abs(d) <= math.log2(1.1)):.0f}%"
          f"   +/-25%: {100*np.mean(np.abs(d) <= math.log2(1.25)):.0f}%")
    print(f"     optimiser hit the 0.25x/16x search bound: {100*hit_clamp/max(n_soft_tot,1):.1f}%")

    print("\n3) restricting the ratio band [1/b, b] (GT sequence pair):")
    print(f"{'b':>6} {'cost':>8} {'blocks in band':>15}")
    for b in BANDS:
        k = sum(1 for r in ratios_gt if 1.0 / b <= r <= b)
        print(f"{b:6.1f} {np.mean(band_cost[b]):8.4f} {100.0*k/max(len(ratios_gt),1):14.0f}%")


if __name__ == "__main__":
    main()
