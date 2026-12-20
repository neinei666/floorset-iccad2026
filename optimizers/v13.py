"""Progressive wire-first refinement of a v12 layout, using only solver inputs."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v12
from v10_rows import _load
from refit import net_arrays, wire, refine
from second_axis import alternate
from v9a_rerank import overlaps, violations

# Kernel, first phase length, column and row initializers (scale, pin blend),
# LP iteration cap and pressure on missed anchored boundaries.
PLANS = (
    ("wire", 24000, (1.20, 0.94), (1.0, 0.93), 4, 3.0),
    ("dense", 44000, (1.20, 0.75), (1.0, 0.75), 6, 8.0),
    ("anchor", 36000, (0.87, 0.40), (0.84, 0.55), 4, 3.0),
)


class Progressive(v12.Portfolio):
    plan_count = 3
    observer = None

    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.plans = [
            (_load("search_rows_" + name), name, *params) for name, *params in PLANS[: self.plan_count]
        ]

    def solve(
        self,
        block_count,
        area_targets,
        b2b_connectivity,
        p2b_connectivity,
        pins_pos,
        constraints,
        target_positions=None,
    ):
        orig = super().solve(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            target_positions,
        )
        n = block_count
        if n < 3 or n > 160 or constraints is None:
            return orig
        cons = np.asarray(constraints[:n], dtype=int)
        if cons.shape != (n, 5) or np.all(cons[:, 1] != 0):
            return orig
        start = np.asarray(orig, dtype=np.float64)
        if self.observer is not None:
            self.observer("v12", start)
        area = np.asarray(area_targets[:n], dtype=np.float64)
        b = v12._as_matrix(b2b_connectivity, 3)
        p = v12._as_matrix(p2b_connectivity, 3)
        t = v12._as_matrix(pins_pos, 2)
        net = net_arrays(b, p, t, n)
        h0 = max(1e-12, wire(start, net))
        a0 = np.prod((start[:, :2] + start[:, 2:]).max(0))
        pre = cons[:, 1] != 0
        hard = (cons[:, 0] != 0) | pre
        target = (area[~hard].sum() + start[hard, 2:].prod(1).sum()) / 0.966
        mib0 = violations(*start.T[:, None, :], cons)[3][0]

        def score(q):
            if (
                not np.isfinite(q).all()
                or (q[:, :2] < 0).any()
                or (q[:, 2:] <= 0).any()
                or not np.array_equal(q[pre], start[pre])
                or not np.array_equal(q[hard, 2:], start[hard, 2:])
                or (np.abs(q[~hard, 2:].prod(axis=1) - area[~hard]) > 0.01 * area[~hard]).any()
                or overlaps(*q.T[:, None, :]).any()
            ):
                return np.inf
            box, bb, gg, mm, denom = violations(*q.T[:, None, :], cons)
            if mm[0] > mib0:
                return np.inf
            return (wire(q, net) / h0 + max(target, box[0]) / a0) * np.exp(
                2 * (bb[0] + gg[0] + mm[0]) / denom
            )

        best, value = start, score(start)
        for search, name, steps, col, row, iterations, pressure in self.plans:
            for transpose, (scale, blend) in [(True, col), (False, row)]:
                pos = alternate(start, cons, area, b, p, t, search, transpose, steps, scale, blend)
                if not np.isfinite(score(pos)) or np.array_equal(pos, start):
                    continue
                refined = refine(pos, cons, area, net, iterations, pressure)
                for q in (pos, refined):
                    candidate = score(q)
                    if candidate < value - 1e-12:
                        best, value = q, candidate
            if self.observer is not None:
                self.observer(name, best)
        return best.tolist()
