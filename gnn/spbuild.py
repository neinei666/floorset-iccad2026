"""Turning a sequence pair into a physical layout.

Three pieces that Stage 2 needs and nothing in Stage 1 provides:

1. `order_from_probs` -- a noisy pairwise "i before j" tournament -> a total
   order.  Borda score + adjacent-swap local search, deterministic, O(n^2).

2. `boundary_repair` -- the four boundary bits have an *exact* meaning in a
   sequence pair.  With F_b = {j : j<b in Gamma+ and j<b in Gamma-} and
   G_b = {j : j<b in Gamma+ and b<j in Gamma-}, the decoder gives

       x_b = 0            <=>  F_b = empty  <=>  b precedes, in Gamma-, every
                                                Gamma+ predecessor
       x_b + w_b = W      <=>  b follows,  in Gamma-, every Gamma+ successor
       y_b = 0            <=>  G_b = empty  <=>  b follows,  in Gamma-, every
                                                Gamma+ predecessor
       y_b + h_b = H      <=>  b precedes, in Gamma-, every Gamma+ successor

   so every boundary requirement is a pure ordering requirement on Gamma-.  Any
   pair of permutations is a legal sequence pair, hence the repair below can
   always succeed by re-inserting the constrained blocks (see
   docs/08_第二阶段_实现.md).

3. `legalize` -- the decoder places a packing at an arbitrary origin; preplaced
   blocks have to sit at their given absolute coordinates.  An area-preserving
   anisotropic map (x -> s*x + tx, y -> y/s + ty) matches the packing to the
   anchors without changing any block area, then a push/compact repair removes
   the overlaps that pinning introduces.
"""
from __future__ import annotations

import math

import numpy as np

from common import LEFT, BELOW, ABOVE, RIGHT
from sp import decode_sp, bbox

BND_LEFT, BND_RIGHT, BND_TOP, BND_BOTTOM = 1, 2, 4, 8


# ---------------------------------------------------------------- ordering
def order_from_probs(P, init=None, max_passes=8):
    """Total order from a tournament P[i, j] = P(i before j), i != j."""
    n = P.shape[0]
    if n == 0:
        return []
    if init is not None:
        order = list(init)
    else:
        score = P.sum(axis=1)               # expected number of later blocks
        order = list(np.argsort(-score, kind="stable"))
    pos = np.empty(n, dtype=np.int64)
    for k, b in enumerate(order):
        pos[b] = k
    for _ in range(max_passes):
        changed = False
        for k in range(n - 1):
            a, b = order[k], order[k + 1]
            if P[a, b] < 0.5:               # b should come first
                order[k], order[k + 1] = b, a
                pos[b], pos[a] = k, k + 1
                changed = True
        if not changed:
            break
    return order


def probs_from_classes(classes, logits=None):
    """4-class distribution per pair -> (P_plus, P_minus) tournaments.

    classes: (P, 4) probabilities for the canonical pair (I[k] < J[k]).
    Returns two dense n x n matrices.
    """
    raise NotImplementedError  # filled in by model.py; kept here for reference


def pair_probs_to_tournaments(n, I, J, probs4):
    """(P_total, 4) -> two dense tournaments P_plus / P_minus."""
    Pp = np.full((n, n), 0.5)
    Pm = np.full((n, n), 0.5)
    # class 0 = i left of j   -> i before j in both
    # class 1 = i below j     -> i before j in +, after j in -
    # class 2 = j below i     -> after in +, before in -
    # class 3 = j left of i   -> after in both
    p_plus = probs4[:, LEFT] + probs4[:, BELOW]      # i before j in Gamma+
    p_minus = probs4[:, LEFT] + probs4[:, ABOVE]     # i before j in Gamma-
    Pp[I, J] = p_plus
    Pp[J, I] = 1.0 - p_plus
    Pm[I, J] = p_minus
    Pm[J, I] = 1.0 - p_minus
    np.fill_diagonal(Pp, 0.5)
    np.fill_diagonal(Pm, 0.5)
    return Pp, Pm


# ---------------------------------------------------------------- boundary
def boundary_repair(gm, gp, bnd, passes=8):
    """Re-insert boundary blocks in Gamma- until all four conditions hold.

    `gm` is modified (returned) ; `gp` is not touched.  Each move takes a block
    out of Gamma- and puts it back at the tightest index that satisfies its
    bits, which is exactly a minimal re-ordering.
    """
    gm = list(gm)
    n = len(gm)
    posp = np.empty(n, dtype=np.int64)
    for k, b in enumerate(gp):
        posp[b] = k
    for _ in range(passes):
        moved = False
        for b in range(n):
            bits = int(bnd[b])
            if bits == 0:
                continue
            pom = {v: k for k, v in enumerate(gm)}
            kb = pom[b]
            preds = [j for j in range(n) if posp[j] < posp[b]] if (bits & 3) or (bits & 8) else []
            succs = [j for j in range(n) if posp[j] > posp[b]] if (bits & 12) else []

            lo, hi = 0, n - 1          # allowed insertion index in gm-without-b
            if bits & BND_LEFT:        # b before every Gamma+ predecessor
                if preds:
                    hi = min(hi, min(pom[j] for j in preds))
            if bits & BND_BOTTOM:      # every predecessor before b
                if preds:
                    lo = max(lo, max(pom[j] for j in preds))
            if bits & BND_RIGHT:       # every Gamma+ successor before b
                if succs:
                    lo = max(lo, max(pom[j] for j in succs))
            if bits & BND_TOP:         # b before every Gamma+ successor
                if succs:
                    hi = min(hi, min(pom[j] for j in succs))
            if lo > hi:                # incompatible bits (e.g. LEFT+TOP): be lenient
                continue
            if lo <= kb <= hi:
                continue
            target = min(max(kb, lo), hi)
            gm.pop(kb)
            gm.insert(target, b)
            moved = True
        if not moved:
            break
    return gm


def count_boundary_violations(x, y, w, h, bnd, tol=1e-6):
    n = len(x)
    if n == 0:
        return 0
    x0 = min(x)
    y0 = min(y)
    x1 = max(x[i] + w[i] for i in range(n))
    y1 = max(y[i] + h[i] for i in range(n))
    bad = 0
    for i in range(n):
        bits = int(bnd[i])
        if bits == 0:
            continue
        ok = True
        if bits & BND_LEFT:
            ok = ok and (x[i] - x0 <= tol)
        if bits & BND_RIGHT:
            ok = ok and (x1 - (x[i] + w[i]) <= tol)
        if bits & BND_BOTTOM:
            ok = ok and (y[i] - y0 <= tol)
        if bits & BND_TOP:
            ok = ok and (y1 - (y[i] + h[i]) <= tol)
        if not ok:
            bad += 1
    return bad


# ------------------------------------------------------------- legalisation
def _overlaps(x, y, w, h, pairs=None):
    n = len(x)
    out = []
    for i in range(n):
        xi1 = x[i] + w[i]
        yi1 = y[i] + h[i]
        for j in range(i + 1, n):
            ox = min(xi1, x[j] + w[j]) - max(x[i], x[j])
            if ox <= 1e-9:
                continue
            oy = min(yi1, y[j] + h[j]) - max(y[i], y[j])
            if oy > 1e-9:
                out.append((ox * oy, i, j, ox, oy))
    return out


def resolve_overlaps(x, y, w, h, movable, iters=200, prefer=None):
    """Push the movable block of every colliding pair along the cheap axis.

    `prefer` optionally maps a pair to the axis (0=x, 1=y) that should be used,
    which the caller derives from the sequence pair so that pushing does not
    fight the predicted order.
    """
    n = len(x)
    x = list(x)
    y = list(y)
    for _ in range(iters):
        ov = _overlaps(x, y, w, h)
        if not ov:
            break
        ov.sort(reverse=True)
        _, i, j, ox, oy = ov[0]
        mi, mj = movable[i], movable[j]
        if not mi and not mj:
            break
        if mi and not mj:
            a, b = i, j
        elif mj and not mi:
            a, b = j, i
        else:                                   # both free: move the smaller one
            a, b = (i, j) if w[i] * h[i] <= w[j] * h[j] else (j, i)
        axis = prefer(a, b) if prefer is not None else (0 if ox <= oy else 1)
        if axis == 0:
            if x[a] >= x[b]:
                x[a] = x[b] + w[b] + 1e-6
            else:
                x[a] = x[b] - w[a] - 1e-6
        else:
            if y[a] >= y[b]:
                y[a] = y[b] + h[b] + 1e-6
            else:
                y[a] = y[b] - h[a] - 1e-6
    return x, y


def compact(x, y, w, h, movable, iters=2):
    """Left/down compaction of the movable blocks (order preserving)."""
    n = len(x)
    x = list(x)
    y = list(y)
    for _ in range(iters):
        for i in sorted(range(n), key=lambda k: x[k]):
            if not movable[i]:
                continue
            best = -math.inf
            for j in range(n):
                if j == i:
                    continue
                if min(y[i] + h[i], y[j] + h[j]) - max(y[i], y[j]) <= 1e-9:
                    continue
                if x[j] + w[j] <= x[i] + 1e-9:
                    best = max(best, x[j] + w[j])
            if best == -math.inf:
                best = 0.0
            if best < x[i]:
                x[i] = best
        for i in sorted(range(n), key=lambda k: y[k]):
            if not movable[i]:
                continue
            best = -math.inf
            for j in range(n):
                if j == i:
                    continue
                if min(x[i] + w[i], x[j] + w[j]) - max(x[i], x[j]) <= 1e-9:
                    continue
                if y[j] + h[j] <= y[i] + 1e-9:
                    best = max(best, y[j] + h[j])
            if best == -math.inf:
                best = 0.0
            if best < y[i]:
                y[i] = best
    return x, y


def fit_scale_to_pins(x, y, w, h, anchors, s_grid=None):
    """Area-preserving anisotropic fit of a packing to fixed anchor points.

    x -> s*x + tx,  y -> y/s + ty  keeps w_i*h_i constant.  With no anchors the
    scale that makes the bounding box square-ish is used.
    """
    n = len(x)
    if not anchors:
        xs0, xs1 = min(x), max(x[i] + w[i] for i in range(n))
        ys0, ys1 = min(y), max(y[i] + h[i] for i in range(n))
        cw = max(xs1 - xs0, 1e-9)
        ch = max(ys1 - ys0, 1e-9)
        s = math.sqrt(ch / cw)
        return s, -s * xs0, -ys0 / s
    if s_grid is None:
        s_grid = np.exp(np.linspace(math.log(0.4), math.log(2.5), 41))
    best = None
    for s in s_grid:
        sx = np.array([s * x[i] + 0 for i, _, _ in anchors])
        # tx that best matches all anchors on x, ty on y
        tx = float(np.mean([ax - s * x[i] for i, ax, _ in anchors]))
        ty = float(np.mean([ay - y[i] / s for i, _, ay in anchors]))
        err = 0.0
        for i, ax, ay in anchors:
            err += (s * x[i] + tx - ax) ** 2 + (y[i] / s + ty - ay) ** 2
        if best is None or err < best[0]:
            best = (err, s, tx, ty)
    return best[1], best[2], best[3]


def transform_layout(x, y, w, h, s, tx, ty, scale_dims=True, movable=None):
    """Apply the anisotropic map; pinned blocks keep their size."""
    n = len(x)
    nx = [0.0] * n
    ny = [0.0] * n
    nw = [0.0] * n
    nh = [0.0] * n
    for i in range(n):
        nx[i] = s * x[i] + tx
        ny[i] = y[i] / s + ty
        if scale_dims and (movable is None or movable[i]):
            nw[i] = w[i] * s
            nh[i] = h[i] / s
        else:
            nw[i] = w[i]
            nh[i] = h[i]
    return nx, ny, nw, nh


def to_positions(x, y, w, h):
    return [[float(x[i]), float(y[i]), float(w[i]), float(h[i])] for i in range(len(x))]
