"""v9a: reuse v8 GNN, SP, row assignments and widths. Rank finished layouts.

No labels, reference HPWL, reference area or case IDs enter the solver.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v8_gnn as v8
import place as pl


def overlaps(x, y, w, h, eps=1e-9):
    """Return a mask of layouts with positive overlap. Batch in small chunks."""
    bad = np.zeros(len(x), dtype=bool)
    ids = np.arange(x.shape[1])
    for k in range(0, len(x), 24):
        sl = slice(k, k+24)
        X, Y = x[sl], y[sl]
        xx = (X+w[sl])[:, :, None] > X[:, None, :] + eps
        yy = (Y+h[sl])[:, :, None] > Y[:, None, :] + eps
        both = xx & yy
        both[:, ids, ids] = False
        bad[sl] = (both & both.transpose(0, 2, 1)).any(axis=(1, 2))
    return bad


def finish_batch(pool, bnd, pre, top, keep_contact=False, fast=False):
    """Vectorized equivalent of place._finish. Row ends are in disjoint y bands."""
    x, y, w, h = (np.stack([c[i] for c in pool]) for i in range(2, 6))
    right = (x+w).max(axis=1)
    if top:
        dy = (y+h).max(axis=1) - np.array([c[6] for c in pool])
        y[:, top] += np.where(dy > 1e-9, dy, 0.)[:, None]
        if fast:
            # Short fixed blocks may not reach the top of the final row.
            target = (y+h).max(1, keepdims=True)
            y[:, top] = np.where(target-(y+h)[:, top] > 1e-9, target-h[:, top], y[:, top])
    # Last right-constrained block in each row may move right, subject to obstacles.
    ends = [(k, row[-1]) for k, c in enumerate(pool) for row in c[1]
            if row and bnd[row[-1]] & 2]
    if ends:
        k, i = np.array(ends).T
        nx = right[k] - w[k, i]
        dx = np.minimum((nx+w[k, i])[:, None], (x+w)[k]) - np.maximum(nx[:, None], x[k])
        dy = np.minimum((y+h)[k, i, None], (y+h)[k]) - np.maximum(y[k, i, None], y[k])
        hit = (dx > 1e-9) & (dy > 1e-9)
        hit[np.arange(len(i)), i] = False
        ok = ~hit.any(axis=1)
        if keep_contact:
            ok &= nx > x[k, i] + 1e-9  # don't create a tiny gap next to a cluster
        x[k[ok], i[ok]] = nx[ok]
    bad = overlaps(x, y, w, h)
    if bad.any() and (not fast or bad.all()):
        for k in np.flatnonzero(bad):
            pl._repair(x[k], y[k], w[k], h[k], pre)
        bad[bad] = overlaps(x[bad], y[bad], w[bad], h[bad])
    return x, y, w, h, ~bad


def groups(column):
    return [ids for g in np.unique(column) if g > 0
            if len(ids := np.flatnonzero(column == g)) > 1]


def violations(x, y, w, h, cons):
    """Count edge failures, disconnected components and distinct ordered shapes."""
    mib, clu, bnd = cons[:, 2:5].astype(int).T
    clusters, masters = groups(clu), groups(mib)
    count = np.count_nonzero(bnd) + sum(len(g)-1 for g in clusters+masters)
    r, t = x+w, y+h
    left, bot = x.min(1, keepdims=True), y.min(1, keepdims=True)
    right, top = r.max(1, keepdims=True), t.max(1, keepdims=True)
    missed = np.zeros(x.shape, dtype=bool)
    for bit, gap in [(1, x-left), (2, right-r), (4, top-t), (8, y-bot)]:
        missed |= ((bnd & bit) != 0) & (gap >= 1e-6)
    vb = missed.sum(1)
    vg, vm = np.zeros_like(vb), np.zeros_like(vb)
    for ids in clusters:
        # Contact graph for non-overlapping rectangles. No tolerance for a gap.
        X, Y, R, T = (a[:, ids] for a in (x, y, r, t))
        dx = np.minimum(R[:, :, None], R[:, None, :]) - np.maximum(X[:, :, None], X[:, None, :])
        dy = np.minimum(T[:, :, None], T[:, None, :]) - np.maximum(Y[:, :, None], Y[:, None, :])
        reach = ((dx >= 0) & (dy > 0)) | ((dy >= 0) & (dx > 0))
        for j in range(len(ids)):
            reach |= reach[:, :, j, None] & reach[:, None, j, :]
        # Each component has one vertex with no lower-numbered reachable vertex.
        vg += (~np.tril(reach, -1).any(2)).sum(1) - 1
    for ids in masters:
        for k, (ws, hs) in enumerate(zip(w[:, ids].tolist(), h[:, ids].tolist())):
            vm[k] += len({(round(a, 4), round(b, 4)) for a,b in zip(ws, hs)})-1
    bbox = ((right-left)*(top-bot)).ravel()
    return bbox, vb, vg, vm, max(1, count)


class V9Optimizer(v8.GNNOptimizer):
    fast = False
    keep_contact = False
    capture = False  # Enable only for the separate, offline diagnostics.
    def select_pool(self, pool, area, cons, wl, hl, pre_xy, top, bnet, pnet):
        fixed, pre = cons[:, 0] != 0, cons[:, 1] != 0
        locked = fixed | pre
        x, y, w, h, valid = finish_batch(pool, cons[:, 4].astype(int), pre, top, self.keep_contact, self.fast)
        valid &= (np.isfinite(x+y+w+h) & (w > 0) & (h > 0)).all(1)
        valid &= (locked | (np.abs(w*h-area) <= .01*area)).all(1)
        valid &= (~locked | ((w == wl) & (h == hl))).all(1)
        for j in np.flatnonzero(pre):
            valid &= (x[:, j] == pre_xy[j][0]) & (y[:, j] == pre_xy[j][1])
        if not valid.any():
            return None  # fall back to the v8 path
        old = np.array([c[0] for c in pool])
        ref = int(np.argmin(np.where(valid, old, np.inf)))
        bbox, vb, vg, vm, denom = violations(x, y, w, h, cons)
        hpwl = np.array([pl._hpwl(*row, bnet, pnet) for row in zip(x, y, w, h)])
        vrel = (vb+vg+vm)/denom
        proxy = .5*((hpwl+1e-12)/(hpwl[ref]+1e-12)+bbox/bbox[ref]) * np.exp(2*vrel)
        pick = int(np.argmin(np.where(valid, proxy, np.inf)))
        if self.capture:
            self.last_pool = dict(valid=valid, original=ref, chosen=pick, hpwl=hpwl,
                                  bbox=bbox, v_boundary=vb, v_mib=vm, v_grouping=vg,
                                  v_rel=vrel, proxy=proxy, positions=np.stack((x,y,w,h), axis=2))
        return np.column_stack((x[pick], y[pick], w[pick], h[pick])).tolist()
