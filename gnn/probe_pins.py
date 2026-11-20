"""Can a decoded sequence pair be made *feasible* when a few blocks are pinned?

Preplaced blocks must sit at their exact given (x, y, w, h); a decoded packing
puts them wherever the topology decides.  This probe measures the repair:

    decode -> area-preserving anisotropic fit to the pinned anchors
           -> push pinned/free overlaps apart -> compact

and reports how much area that costs, at several relation-error rates.

Usage:  python work/gnn/probe_pins.py --cases 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import spbuild as SB  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)
from sp import decode_sp  # noqa: E402

LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20]


def corrupt(P, n, p, rng):
    if p <= 0:
        return P
    I, J = np.triu_indices(n, 1)
    flip = rng.random(len(I)) < p
    v = P[I, J].copy()
    v[flip] = 1.0 - v[flip]
    P = P.copy()
    P[I, J] = v
    P[J, I] = 1.0 - v
    return P


def build(gp0, gm0, n, p, rng, cons_bnd):
    cls = C.pair_orders(gp0, gm0, n)[2]
    I, J = C.triu_pairs(n)
    p_plus = np.isin(cls, [C.LEFT, C.BELOW]).astype(float)
    p_minus = np.isin(cls, [C.LEFT, C.ABOVE]).astype(float)
    Pp = np.full((n, n), 0.5)
    Pm = np.full((n, n), 0.5)
    Pp[I, J] = p_plus; Pp[J, I] = 1 - p_plus
    Pm[I, J] = p_minus; Pm[J, I] = 1 - p_minus
    np.fill_diagonal(Pp, 0.5); np.fill_diagonal(Pm, 0.5)
    Pp = corrupt(Pp, n, p, rng)
    Pm = corrupt(Pm, n, p, rng)
    gp = SB.order_from_probs(Pp)
    gm = SB.order_from_probs(Pm)
    gm = SB.boundary_repair(gm, gp, cons_bnd)
    return gp, gm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shapes", default="gt", choices=["gt", "area"])
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    cache = []
    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_target)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        sp = C.sp_from_rects(x, y, w, h)
        if sp is None:
            continue
        cons = torch.as_tensor(np.array(constraints)[:n]).clone()
        cache.append(dict(idx=idx, n=n, inputs=inputs, baseline=baseline,
                          target_pos=target_pos, w=w, h=h, x=x, y=y, sp=sp,
                          cons=cons, area=np.asarray(area_target[:n], dtype=float)))
    print(f"prepared {len(cache)} cases, shapes={args.shapes}")

    for p in LEVELS:
        costs, feas, agap, hgap, vv, ns, rt = [], [], [], [], [], [], []
        for c in cache:
            n = c["n"]
            cons = c["cons"]
            bnd = cons[:, 4].numpy().astype(int)
            pre = cons[:, 1].numpy() != 0
            fix = cons[:, 0].numpy() != 0
            locked = pre | fix
            gp, gm = build(c["sp"][0], c["sp"][1], n, p, rng, bnd)

            if args.shapes == "gt":
                w = c["w"].copy(); h = c["h"].copy()
            else:
                s = np.sqrt(c["area"])
                w = s.copy(); h = s.copy()
            # locked blocks keep the given size; free blocks follow the shape policy
            w = np.where(locked, c["w"], w)
            h = np.where(locked, c["h"], h)

            xx, yy = decode_sp(gp, gm, list(w), list(h))
            movable = [not pre[i] for i in range(n)]
            anchors = [(i, float(c["x"][i]), float(c["y"][i])) for i in range(n) if pre[i]]
            s, tx, ty = SB.fit_scale_to_pins(xx, yy, w, h, anchors)
            xx, yy, w2, h2 = SB.transform_layout(xx, yy, w, h, s, tx, ty,
                                                movable=movable)
            # pinned blocks go back to their exact coordinates / size
            for i in range(n):
                if pre[i]:
                    xx[i], yy[i] = float(c["x"][i]), float(c["y"][i])
                    w2[i], h2[i] = float(c["w"][i]), float(c["h"][i])
                elif fix[i]:
                    w2[i], h2[i] = float(c["w"][i]), float(c["h"][i])
            prefer = None
            xx, yy = SB.resolve_overlaps(xx, yy, w2, h2, movable, prefer=prefer)
            xx, yy = SB.compact(xx, yy, w2, h2, movable, iters=1)
            for i in range(n):                      # pinning must stay exact
                if pre[i]:
                    xx[i], yy[i] = float(c["x"][i]), float(c["y"][i])

            pos = SB.to_positions(xx, yy, w2, h2)
            m = evaluate_solution({"positions": pos, "runtime": 1e-6}, c["baseline"],
                                  cons, c["inputs"][1], c["inputs"][2], c["inputs"][3],
                                  c["inputs"][0], c["target_pos"], median_runtime=1e-6)
            costs.append(m.cost); feas.append(m.is_feasible)
            agap.append(m.area_gap); hgap.append(m.hpwl_gap)
            vv.append(m.violations_relative); ns.append(n)

        print(f"p={p:5.2f}  cost {compute_total_score(costs, ns):7.4f}  "
              f"feasible {100*np.mean(feas):5.1f}%  area_gap {np.median(agap):+6.3f}  "
              f"hpwl_gap {np.median(hgap):+6.3f}  V {np.median(vv):5.3f}")


if __name__ == "__main__":
    main()
