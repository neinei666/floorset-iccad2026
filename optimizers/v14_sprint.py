"""Short search budget, starting directly from a graph-based centroid estimate."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v8_gnn as base
from v10_rows import _load
from v12 import _as_matrix
from v9a_rerank import violations, overlaps
from refit import net_arrays, wire, refine
from second_axis import alternate


def seed_positions(area, cons, net, targets):
    n = len(area)
    i, j, w, pins = net
    b = j < n
    size = np.sqrt(area)
    dims = np.column_stack([size, size])
    hard = (cons[:, :2] != 0).any(axis=1)
    pre = cons[:, 1] != 0
    if hard.any():
        dims[hard] = targets[hard, 2:]
    for m in np.unique(cons[:, 2]):
        if m <= 0:
            continue
        ids = cons[:, 2] == m
        if (hard & ids).any():
            same = dims[hard & ids][0]
            if np.all(np.abs(same.prod() - area[ids & ~hard]) <= 0.01 * area[ids & ~hard]):
                dims[ids & ~hard] = same
    extent = pins.max(axis=0, initial=1.0)
    extent = np.maximum(extent * np.sqrt(area.sum() / 0.965 / extent.prod()), 1)
    if pre.any():
        extent = np.maximum(extent, (targets[pre, :2] + dims[pre]).max(axis=0))
    link = np.zeros((n, n))
    np.add.at(link, (i[b], j[b]), w[b])
    link += link.T.copy()
    strength = np.bincount(i[~b], w[~b], minlength=n)
    centers = np.tile(extent * 0.5, (n, 1))
    for axis in range(2):
        pull = np.bincount(i[~b], w[~b] * pins[j[~b] - n, axis], minlength=n)
        centers[:, axis] = np.divide(pull, strength, out=centers[:, axis], where=strength > 0)
    centers = np.clip(centers, dims * 0.5, extent - dims * 0.5)
    centers[pre] = targets[pre, :2] + dims[pre] * 0.5
    for axis, lo, hi in [(0, 1, 2), (1, 8, 4)]:
        atlo = ((cons[:, 4] & lo) != 0) & ~pre
        athi = ((cons[:, 4] & hi) != 0) & ~pre
        centers[atlo, axis] = dims[atlo, axis] * 0.5
        centers[athi, axis] = extent[axis] - dims[athi, axis] * 0.5
    deg = link.sum(1)
    move = (strength == 0) & (deg > 0) & ~pre & (cons[:, 4] == 0)
    for _ in range(3):
        centers[move] = (link[move] @ centers) / deg[move, None]
    seed = np.column_stack((centers - dims / 2, dims))
    seed[pre] = targets[pre]
    return seed


class Sprint(base.FloorplanOptimizer):
    rounds = 1
    steps = 6200

    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.search = _load("search_rows_groups")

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
        n = block_count
        area = np.asarray(area_targets[:n], float)
        cons = np.asarray(constraints[:n], int) if constraints is not None else np.zeros((n, 5), int)
        b = _as_matrix(b2b_connectivity, 3)
        p = _as_matrix(p2b_connectivity, 3)
        t = _as_matrix(pins_pos, 2)
        net = net_arrays(b, p, t, n)
        targets = (
            np.asarray(target_positions[:n], float)
            if target_positions is not None
            else np.zeros((n, 4))
        )
        seed = seed_positions(area, cons, net, targets)
        h0 = max(1.0e-12, wire(seed, net))
        a0 = area.sum() / 0.965
        pre = cons[:, 1] != 0
        hard = (cons[:, :2] != 0).any(1)

        def score(q):
            if (
                not np.isfinite(q).all()
                or (q[:, :2] < 0).any()
                or (q[:, 2:] <= 0).any()
                or not np.array_equal(q[pre], targets[pre])
                or not np.array_equal(q[hard, 2:], targets[hard, 2:])
                or (np.abs(q[~hard, 2:].prod(1) - area[~hard]) > 0.01 * area[~hard]).any()
                or overlaps(*q.T[:, None, :]).any()
            ):
                return np.inf
            box, bb, gg, mm, denom = violations(*q.T[:, None, :], cons)
            return (wire(q, net) / h0 + max(1.0, box[0] / a0)) * np.exp(
                2 * (bb[0] + gg[0] + mm[0]) / denom
            )

        best, value = None, np.inf
        for trans in (True, False):
            q = alternate(
                seed, cons, area, b, p, t, self.search, trans, self.steps, 1.14 if trans else 0.92, 0.7
            )
            candidate = score(q)
            if candidate < value:
                best, value = q, candidate
        if best is None:
            from v9c_shared import SharedOptimizer

            return SharedOptimizer().solve(
                n,
                area_targets,
                b2b_connectivity,
                p2b_connectivity,
                pins_pos,
                constraints,
                target_positions,
            )
        fit = refine(best, cons, area, net, self.rounds, 6.0)
        return (fit if score(fit) < value else best).tolist()
