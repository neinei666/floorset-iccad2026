"""Detailed placement: net-aware exchanges and LP-guided separation changes."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v12
import v13
from v9a_rerank import overlaps, violations
from refit import net_arrays, wire
from exchange import exchange
from adjust14 import squeeze


class FinalPlacement(v13.Progressive):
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
            self.observer("v13", start)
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

        swapped = exchange(start, cons, area, net, score, 9)
        if self.observer is not None:
            self.observer("swapped", swapped)
        final = squeeze(swapped, cons, area, net, score, 16)
        return final.tolist()
