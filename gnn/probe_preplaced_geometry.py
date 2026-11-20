"""Where are the preplaced blocks, and how much of the layout do they pin?

Answers the question that decides the Stage-2 architecture: if the preplaced
blocks sit on the frame, the interior is free and a sequence pair can be decoded
with simple wall handling; if they are scattered through the middle, the SP has
to be consistent with a skeleton and needs a much stronger repair step.

Usage:  python work/gnn/probe_preplaced_geometry.py [--limit 100]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import ContestEvaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset

    rows = []
    for idx in range(min(args.limit, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_target)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        cons = np.asarray(constraints)[:n]
        fixed = np.nonzero(cons[:, 0] != 0)[0]
        pre = np.nonzero(cons[:, 1] != 0)[0]
        W = x.max() + w.max() if n else 0
        W = (x + w).max()
        H = (y + h).max()
        xmin, ymin = x.min(), y.min()
        # is a preplaced block on the outer frame of the GT packing?
        on_frame = 0
        for i in pre:
            if (x[i] - xmin <= 1e-6 or W - (x[i] + w[i]) <= 1e-6
                    or y[i] - ymin <= 1e-6 or H - (y[i] + h[i]) <= 1e-6):
                on_frame += 1
        pinned_area = float((w[pre] * h[pre]).sum()) if len(pre) else 0.0
        rows.append(dict(
            idx=idx, n=n, n_fixed=len(fixed), n_pre=len(pre),
            pre_on_frame=on_frame,
            pre_area_frac=pinned_area / max(W * H, 1e-9),
            pre_hull_frac=0.0,
        ))

    n_pre = np.array([r["n_pre"] for r in rows])
    print(f"cases {len(rows)}   preplaced per case: mean {n_pre.mean():.1f} "
          f"min {n_pre.min()} max {n_pre.max()}   zero-preplaced cases "
          f"{int((n_pre == 0).sum())}")
    fr = [r["pre_on_frame"] / r["n_pre"] for r in rows if r["n_pre"]]
    print(f"fraction of preplaced blocks lying on the GT frame: "
          f"median {np.median(fr):.3f}  mean {np.mean(fr):.3f}")
    print(f"preplaced area fraction of the GT bbox: "
          f"median {np.median([r['pre_area_frac'] for r in rows]):.3f}")
    nfix = np.array([r["n_fixed"] for r in rows])
    print(f"fixed-shape blocks per case: mean {nfix.mean():.1f} max {nfix.max()}")

    print()
    print(f"{'idx':>4} {'n':>4} {'fix':>4} {'pre':>4} {'onframe':>8} {'areafrac':>9}")
    for r in rows[:30]:
        print(f"{r['idx']:>4} {r['n']:>4} {r['n_fixed']:>4} {r['n_pre']:>4} "
              f"{r['pre_on_frame']:>8} {r['pre_area_frac']:>9.3f}")


if __name__ == "__main__":
    main()
