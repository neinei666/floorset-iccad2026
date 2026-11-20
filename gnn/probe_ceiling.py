"""Ceiling probe: what does the *oracle* sequence pair score?

The GNN of Stage 2 can at best reproduce the SP that the ground truth induces.
This script decodes exactly that SP with several shape policies and runs the
official evaluator on it, so we know the ceiling of "SP only" before training.

Also prints the same numbers for an oracle that keeps the GT rectangles, which
is the true optimum-by-construction reference (~cost 1.0).

Usage:  python work/gnn/probe_ceiling.py [--limit N]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import ContestEvaluator, evaluate_solution  # noqa: E402
from sp import decode_sp, bbox  # noqa: E402


def shapes_square(area):
    s = np.sqrt(area)
    return s, s


def shapes_gt_aspect(area, wgt, hgt):
    r = np.clip(wgt / np.maximum(hgt, 1e-9), 1 / 4, 4)
    return np.sqrt(area * r), np.sqrt(area / r)


def shapes_fixed(area, ratio):
    return np.sqrt(area * ratio), np.sqrt(area / ratio)


def score(positions, evaluator, idx, baseline, inputs, target_pos, n):
    area_target, b2b, p2b, pins, constraints = inputs
    m = evaluate_solution(
        {"positions": positions, "runtime": 1e-6}, baseline, constraints,
        b2b, p2b, pins, area_target, target_pos, median_runtime=1e-6,
    )
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    policies = ["gt_rect", "sp+gt_size", "sp+square", "sp+gt_aspect", "sp+ar1.5", "sp+ar0.67"]
    acc = {p: [] for p in policies}
    det = {p: {"dens": [], "V": [], "agap": [], "hgap": [], "cost": []} for p in policies}

    n_cases = min(args.limit, len(ds))
    for idx in range(n_cases):
        sample = ds[idx]
        inputs, labels = sample["input"], sample["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_target)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        wgt, hgt, xgt, ygt = C.rects_from_polys(labels[0], n)
        area = np.asarray(area_target[:n], dtype=np.float64)
        cons = np.asarray(constraints)[:n]

        sp = C.sp_from_rects(xgt, ygt, wgt, hgt)
        if sp is None:
            print(f"case {idx}: cycle in GT extraction")
            continue
        gp, gm = sp

        for pol in policies:
            if pol == "gt_rect":
                w, h, x, y = wgt, hgt, xgt, ygt
            else:
                if pol == "sp+gt_size":
                    w, h = wgt.copy(), hgt.copy()
                elif pol == "sp+square":
                    w, h = shapes_square(area)
                elif pol == "sp+gt_aspect":
                    w, h = shapes_gt_aspect(area, wgt, hgt)
                elif pol == "sp+ar1.5":
                    w, h = shapes_fixed(area, 1.5)
                else:
                    w, h = shapes_fixed(area, 1 / 1.5)
                xx, yy = decode_sp(gp, gm, list(w), list(h))
                x, y = np.asarray(xx), np.asarray(yy)

            pos = [[float(x[i]), float(y[i]), float(w[i]), float(h[i])] for i in range(n)]

            m = score(pos, ev, idx, baseline, inputs, target_pos, n)
            dens = float(area.sum()) / max(m.bbox_area, 1e-9) if pol != "gt_rect" else \
                float((wgt * hgt).sum()) / max(m.bbox_area, 1e-9)
            # `area` is the area target; density of the packing we produced
            dens = float(area.sum()) / max(m.bbox_area, 1e-9)
            det[pol]["dens"].append(dens)
            det[pol]["V"].append(m.violations_relative)
            det[pol]["agap"].append(m.area_gap)
            det[pol]["hgap"].append(m.hpwl_gap)
            det[pol]["cost"].append(m.cost)
            acc[pol].append((n, m.cost))

        if idx % 20 == 0:
            row = " ".join(f"{p.split('+')[-1]}={det[p]['cost'][-1]:.3f}" for p in policies)
            print(f"  case {idx:>3} n={n:>3}  {row}")

    print()
    print(f"{'policy':>16} {'cost':>8} {'feas%':>6} {'dens':>6} {'V':>6} {'agap':>7} {'hgap':>7}")
    from iccad2026_evaluate import compute_total_score
    for pol in policies:
        d = det[pol]
        costs = np.asarray(d["cost"])
        ns = [c[0] for c in acc[pol]]
        total = compute_total_score(list(costs), ns)
        feas = 100.0 * float(np.mean(costs < 10))
        print(f"{pol:>16} {total:8.4f} {feas:6.1f} {np.median(d['dens']):6.3f} "
              f"{np.median(d['V']):6.3f} {np.median(d['agap']):7.3f} {np.median(d['hgap']):7.3f}")
    print("\n(cost column = official compute_total_score over the evaluated cases)")


if __name__ == "__main__":
    main()
