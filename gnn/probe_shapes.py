"""For a FIXED sequence pair, how much is the soft-block aspect ratio worth?

The row-fill legaliser of v8 picks every soft block's shape as "fill the row",
which throws away the aspect-ratio freedom.  This probe measures what that costs
by comparing three decoders on the *same* sequence pair:

    square     w = h = sqrt(a)
    shaped     coordinate descent on the per-block aspect ratio r = w/h,
               keeping w*h = a exactly (the decoder is 0.064 ms, so a full
               sweep over n blocks x 9 ratios is affordable)
    rows       the v8 row-fill legaliser

Preplaced blocks are excluded from the feasibility check in all three columns
here -- this probe isolates the shape question; pinning is handled by `place.py`
and its cost is already in the v8 number.

Usage:  python work/gnn/probe_shapes.py --cases 40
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

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)
from sp import decode_sp  # noqa: E402

RATIOS = [0.40, 0.55, 0.70, 0.85, 1.00, 1.20, 1.45, 1.80, 2.30]


def shape_descent(gp, gm, area, locked, wl, hl, bnet, pnet, wsum, A_est,
                  lam=3.0, sweeps=4, ratios=None):
    """Coordinate descent on per-block aspect ratios, area preserved exactly."""
    n = len(area)
    base = np.sqrt(np.maximum(area, 1e-9))
    r = np.ones(n)
    w = base.copy()
    h = base.copy()
    for i in range(n):
        if locked[i] and wl[i] > 0 and hl[i] > 0:
            w[i], h[i] = float(wl[i]), float(hl[i])

    def score(w, h):
        x, y = decode_sp(gp, gm, list(w), list(h))
        X = np.asarray(x); Y = np.asarray(y)
        box = float((X + w).max() * (Y + h).max())
        hp = PL._hpwl(X, Y, w, h, bnet, pnet) / max(wsum, 1e-9)
        return box / A_est + lam * hp / math.sqrt(A_est), X, Y

    J, X, Y = score(w, h)
    for _ in range(sweeps):
        improved = False
        for i in range(n):
            if locked[i]:
                continue
            cur = r[i]
            bestJ, bestR = J, cur
            for rr in (ratios or RATIOS):
                if abs(rr - cur) < 1e-9:
                    continue
                w2 = w.copy(); h2 = h.copy()
                w2[i] = base[i] * math.sqrt(rr)
                h2[i] = base[i] / math.sqrt(rr)
                J2, _, _ = score(w2, h2)
                if J2 < bestJ - 1e-12:
                    bestJ, bestR = J2, rr
            if bestR != cur:
                r[i] = bestR
                w[i] = base[i] * math.sqrt(bestR)
                h[i] = base[i] / math.sqrt(bestR)
                J, X, Y = score(w, h)
                improved = True
        if not improved:
            break
    return w, h, X, Y, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--lam", type=float, default=3.0)
    action = ap.add_argument
    args = ap.parse_args()

    import features as F  # noqa: F401  (not needed, keeps import parity)
    import model as M

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    ck = torch.load(C.GNN_DIR / "ckpt" / "gnn.pt", map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3))
    net.load_state_dict(ck["state"])
    net.eval()

    import infer as INF

    res = {k: dict(cost=[], hpwl=[], area=[], v=[], ns=[], ms=[]) for k in
           ("gt_square", "gt_shaped", "gnn_square", "gnn_shaped", "gnn_rows")}

    def run(tag, c, gp, gm, w, h, X, Y):
        n = c["n"]
        pos = [[float(X[i]), float(Y[i]), float(w[i]), float(h[i])] for i in range(n)]
        cons_ev = c["cons"].clone()
        cons_ev[:, 1] = 0
        m = evaluate_solution({"positions": pos, "runtime": 0.02}, c["baseline"],
                              cons_ev, c["inputs"][1], c["inputs"][2], c["inputs"][3],
                              c["inputs"][0], c["target_pos"], median_runtime=0.02)
        res[tag]["cost"].append(m.cost)
        res[tag]["hpwl"].append(m.hpwl_gap)
        res[tag]["area"].append(m.area_gap)
        res[tag]["v"].append(m.violations_relative)
        res[tag]["ns"].append(n)

    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_t, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_t)
        baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        wgt, hgt, xgt, ygt = C.rects_from_polys(labels[0], n)
        area = np.asarray(area_t[:n], float)
        cons = torch.as_tensor(np.asarray(constraints)[:n].astype(np.float64)).clone()
        consnp = cons.numpy()
        pre = consnp[:, 1] != 0
        fix = consnp[:, 0] != 0
        locked = pre | fix
        wl = np.array([tp[i][2] for i in range(n)])
        hl = np.array([tp[i][3] for i in range(n)])
        pre_xy = {i: (tp[i][0], tp[i][1]) for i in range(n) if pre[i]}
        c = dict(idx=idx, n=n, inputs=inputs, baseline=baseline, target_pos=tp,
                 cons=cons)

        bnet, pnet = PL._prep_net(b2b, p2b, pins)
        wsum = float(np.asarray(b2b)[:, 2].sum()) if len(b2b) else 1.0
        A_est = float(area.sum()) / 0.96

        sp_gt = C.sp_from_rects(xgt, ygt, wgt, hgt)
        probs = INF.predict_probs(net, area_t, b2b, p2b, pins, cons)
        I, J = C.triu_pairs(n)
        Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, probs[0])
        gp = SB.order_from_probs(Pp)
        gm = SB.boundary_repair(SB.order_from_probs(Pm), gp, consnp[:, 4].astype(int))

        for name, sp in (("gt", sp_gt), ("gnn", (gp, gm))):
            if sp is None:
                continue
            g1, g2 = sp
            ws = np.sqrt(area); hs = ws.copy()
            for i in range(n):
                if locked[i] and wl[i] > 0 and hl[i] > 0:
                    ws[i], hs[i] = wl[i], hl[i]
            x, y = decode_sp(g1, g2, list(ws), list(hs))
            run(name + "_square", c, g1, g2, ws, hs, np.asarray(x), np.asarray(y))
            w2, h2, X, Y, _ = shape_descent(g1, g2, area, locked, wl, hl,
                                            bnet, pnet, wsum, A_est, lam=args.lam)
            run(name + "_shaped", c, g1, g2, w2, h2, X, Y)
            if name == "gnn":
                pos = PL.place(g1, g2, area, consnp, wl, hl, pre_xy,
                               b2b=b2b, p2b=p2b, pins=pins, lam=args.lam)
                P = np.array(pos)
                run("gnn_rows", c, g1, g2, P[:, 2], P[:, 3], P[:, 0], P[:, 1])
        if idx % 10 == 0:
            print(f"  case {idx:>3} n={n:>3} done", flush=True)

    print()
    print("%-10s %8s %8s %8s %8s" % ("policy", "cost", "hpwl", "area", "V"))
    for tag, d in res.items():
        if not d["cost"]:
            continue
        print("%-10s %8.4f %8.3f %8.3f %8.3f" % (
            tag, compute_total_score(d["cost"], d["ns"]),
            np.mean(d["hpwl"]), np.mean(d["area"]), np.mean(d["v"])))
    print("\n(preplaced excluded from feasibility in every column)")


if __name__ == "__main__":
    main()
