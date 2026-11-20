"""How accurate do the predicted relations have to be?

Takes the ground-truth sequence pair, corrupts a fraction `p` of the pairwise
relations, rebuilds a consistent SP from the corrupted tournament (Borda order +
boundary re-insertion), decodes it with the ground-truth block sizes and scores
it.  The shapes are held oracle on purpose: this isolates the *topology* error
from the *shape* error, which is Stage 3 work.

Preplaced blocks are excluded from the feasibility check here (the anchor fit is
measured separately) so that infeasibility does not mask the topology signal.

Usage:  python work/gnn/probe_noise.py --cases 30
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
import spbuild as SB  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)
from sp import decode_sp, bbox  # noqa: E402

LEVELS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]


def corrupt(P, n, p, rng):
    """Flip a fraction p of the tournament entries (symmetric, stays a tournament)."""
    if p <= 0:
        return P
    I, J = np.triu_indices(n, 1)
    flip = rng.random(len(I)) < p
    sel = flip & (rng.random(len(I)) < 0.5)      # flip half of the selected, both ways
    v = P[I, J].copy()
    v[flip] = 1.0 - v[flip]
    P = P.copy()
    P[I, J] = v
    P[J, I] = 1.0 - v
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    n_cases = min(args.cases, len(ds))

    # cache the per-case GT state so every level is evaluated on identical data
    cache = []
    for idx in range(n_cases):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_target)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        sp = C.sp_from_rects(x, y, w, h)
        if sp is None:
            continue
        gp0, gm0 = sp
        I, J, cls, _, _ = C.pair_orders(gp0, gm0, n)
        cons = np.asarray(constraints)[:n]
        cache.append(dict(idx=idx, n=n, inputs=inputs, baseline=baseline,
                          target_pos=target_pos, w=w, h=h, x=x, y=y,
                          gp=gp0, gm=gm0, I=I, J=J, cls=cls, cons=cons,
                          area=np.asarray(area_target[:n], dtype=float)))
    print(f"prepared {len(cache)} cases")

    from iccad2026_evaluate import compute_cost
    for repair in (False, True):
        print(f"\n=== boundary repair: {repair} ===")
        print(f"{'p':>6} {'cls_acc':>8} {'cost':>8} {'feas%':>6} {'area/GT':>8} "
              f"{'hpwl_gap':>9} {'V':>6} {'bnd_bad':>8}")
        for p in LEVELS:
            costs, accs, dens, hg, vv, bads, ns = [], [], [], [], [], [], []
            for c in cache:
                n = c["n"]
                Pp = np.full((n, n), 0.5)
                Pm = np.full((n, n), 0.5)
                cls = c["cls"]
                p_plus = np.isin(cls, [C.LEFT, C.BELOW]).astype(float)
                p_minus = np.isin(cls, [C.LEFT, C.ABOVE]).astype(float)
                Pp[c["I"], c["J"]] = p_plus
                Pp[c["J"], c["I"]] = 1 - p_plus
                Pm[c["I"], c["J"]] = p_minus
                Pm[c["J"], c["I"]] = 1 - p_minus
                np.fill_diagonal(Pp, 0.5)
                np.fill_diagonal(Pm, 0.5)
                Pp = corrupt(Pp, n, p, rng)
                Pm = corrupt(Pm, n, p, rng)

                gp = SB.order_from_probs(Pp)
                gm = SB.order_from_probs(Pm)
                if repair:
                    gm = SB.boundary_repair(gm, gp, c["cons"][:, 4].astype(int))

                # accuracy of the rebuilt topology against the GT classes
                _, _, cls2, _, _ = C.pair_orders(gp, gm, n)
                accs.append(float((cls2 == cls).mean()))

                xx, yy = decode_sp(gp, gm, list(c["w"]), list(c["h"]))
                bads.append(SB.count_boundary_violations(xx, yy, c["w"], c["h"],
                                                        c["cons"][:, 4].astype(int)))
                pos = SB.to_positions(xx, yy, c["w"], c["h"])
                cons_ev = torch.tensor(c["cons"]).clone()
                cons_ev[:, 1] = 0          # ignore the preplaced pinning in this probe
                m = evaluate_solution(
                    {"positions": pos, "runtime": 1e-6}, c["baseline"], cons_ev,
                    c["inputs"][1], c["inputs"][2], c["inputs"][3],
                    c["inputs"][0], c["target_pos"], median_runtime=1e-6)
                costs.append(m.cost)
                dens.append(m.bbox_area / max(float((c["w"] * c["h"]).sum()), 1e-9))
                hg.append(m.hpwl_gap)
                vv.append(m.violations_relative)
                ns.append(n)
            print(f"{p:6.2f} {np.mean(accs):8.3f} {compute_total_score(costs, ns):8.4f} "
                  f"{100*np.mean(np.array(costs) < 10):6.1f} {np.median(dens):8.3f} "
                  f"{np.median(hg):9.3f} {np.median(vv):6.3f} {np.mean(bads):8.2f}")


if __name__ == "__main__":
    main()
