"""Candidate search in both axes followed by constrained geometric refinement."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v11 as v11
from v9a_rerank import overlaps, violations
from second_axis import alternate
from refit import net_arrays, wire, refine


def _as_matrix(a, width):
    if a is None or not len(a):
        return np.empty((0, width))
    m = np.asarray(a, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < width:
        raise ValueError("Malformed net or terminal input")
    return np.ascontiguousarray(m[:, :width])


class Portfolio(v11.RefinedRows):
    quick = False

    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.second = v11.rows._load("search_rows_alt")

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
        area = np.asarray(area_targets[:n], dtype=np.float64)
        start = np.asarray(orig, dtype=np.float64)
        b = _as_matrix(b2b_connectivity, 3)
        p = _as_matrix(p2b_connectivity, 3)
        t = _as_matrix(pins_pos, 2)
        net = net_arrays(b, p, t, n)
        h0 = max(1e-12, wire(start, net))
        a0 = np.prod((start[:, :2] + start[:, 2:]).max(0))
        # The row decoder uses density 0.96. Stop rewarding reductions
        # below this estimate when comparing layouts without reference data.
        hard = (cons[:, 0] != 0) | (cons[:, 1] != 0)
        pre = cons[:, 1] != 0
        floor_area = (area[~hard].sum() + start[hard, 2:].prod(axis=1).sum()) / 0.96
        _, _, _, mib0, _ = violations(*start.T[:, None, :], cons)

        def score(layout):
            if (
                not np.isfinite(layout).all()
                or (layout[:, :2] < 0).any()
                or (layout[:, 2:] <= 0).any()
                or not np.array_equal(layout[pre], start[pre])
                or not np.array_equal(layout[hard, 2:], start[hard, 2:])
                or (np.abs(layout[:, 2] * layout[:, 3] - area)[~hard] > 0.01 * area[~hard]).any()
                or overlaps(*layout.T[:, None, :]).any()
            ):
                return np.inf
            bbox, bb, gg, mm, denom = violations(*layout.T[:, None, :], cons)
            if mm[0] > mib0[0]:
                return np.inf
            q = wire(layout, net) / h0 + max(bbox[0], floor_area) / a0
            return q * np.exp(2 * (bb[0] + gg[0] + mm[0]) / denom)

        candidates = [start, alternate(start, cons, area, b, p, t, self.second, True, 12000, 1.0, 0.6)]
        if not self.quick:
            candidates.append(
                alternate(start, cons, area, b, p, t, self.second, False, 12000, 0.9, 0.95)
            )
        ranked = sorted(
            [(score(pos), idx, pos) for idx, pos in enumerate(candidates)], key=lambda item: item[0]
        )
        best, _, out = ranked[0]
        for initial, idx, pos in ranked[: 1 if self.quick else 3]:
            if not np.isfinite(initial) or initial > best * 1.075:
                continue
            proposal = refine(pos, cons, area, net, 1 if self.quick else 3, 3.0)
            cost = score(proposal)
            if cost < best:
                best, out = cost, proposal
        return out.tolist()
