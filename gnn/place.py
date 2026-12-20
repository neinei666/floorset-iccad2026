"""Sequence pair -> legal layout.

The decoder emits a relative packing at an arbitrary origin.  Three things have
to happen before the evaluator will accept it:

* **Area fill.**  A packing decoded with square blocks leaves ~28% whitespace,
  but the area term of the score is measured against the ground-truth bounding
  box, so the layout has to be dense.  Blocks are grouped into rows along the
  Gamma+ order (the "bottom to top" read of the sequence pair) and every row is
  solved so that it exactly spans the canvas.

* **Boundary constraints.**  A block that must touch an edge goes into the row
  that touches that edge (bottom / top) or at the row end (left / right).  In a
  row tiling every row starts at x = 0 and ends at the canvas width, so all four
  boundary types are satisfiable by construction.

* **Preplaced blocks.**  They are pinned at their given absolute coordinates.
  The canvas is built for the *free* blocks only and anchored at the origin of
  the pinned blocks, so the union bounding box stays at the ground-truth canvas
  size instead of growing to "canvas + pinned hull" (what the Stage-1 legalisers
  did, costing ~0.5 of area gap).  Rows that collide with a pinned block skip
  over it, exactly like a shelf packer avoiding an obstacle.

The canvas width and the row count are chosen by actually emitting the layout
for each candidate and keeping the smallest bounding box -- the analytic estimate
misses the interaction between fixed-shape rows and the pinned obstacles.
"""
from __future__ import annotations

import math

import numpy as np

from sp import decode_sp

BND_LEFT, BND_RIGHT, BND_TOP, BND_BOTTOM = 1, 2, 4, 8


def _balanced(order, area, nrows, sep=None):
    n = len(order)
    if n == 0:
        return []
    nrows = max(1, min(nrows, n))
    total = sum(area[i] for i in order)
    cum, acc = [], 0.0
    for i in order:
        acc += area[i]
        cum.append(acc)
    bounds, prev = [0], 0
    for k in range(1, nrows):
        target = total * k / nrows
        idx = prev + 1
        while idx < n - (nrows - k) and cum[idx - 1] < target:
            idx += 1
        if sep is not None:
            # never cut through a cluster / MIB unit: snap to the nearest gap
            best, bestd = idx, 10 ** 9
            for d in range(0, max(6, n // 6)):
                for cand in (idx - d, idx + d):
                    if prev < cand < n - (nrows - k) and sep[cand - 1] and d < bestd:
                        best, bestd = cand, d
            idx = best
        bounds.append(idx)
        prev = idx
    bounds.append(n)
    return [order[bounds[k]:bounds[k + 1]] for k in range(nrows)]


def _unit_order(mid, y0, clu, mib):
    """Order blocks for the row split, keeping cluster / MIB mates contiguous.

    A grouping constraint is satisfied when the union of the group's rectangles
    is a single connected polygon, so the members have to end up adjacent --
    both in the order (so the row split keeps them together) and inside the row.
    """
    units, seen = [], {}
    for i in mid:
        g = clu[i] if clu[i] > 0 else (-mib[i] if mib[i] > 0 else 0)
        key = ("c", g) if g > 0 else ("m", -g) if g < 0 else ("s", i)
        if key in seen:
            seen[key][1].append(i)
        else:
            u = [0.0, [i]]
            seen[key] = u
            units.append(u)
    for u in units:
        u[0] = float(np.mean([y0[j] for j in u[1]]))
    units.sort(key=lambda u: u[0])
    return [j for u in units for j in u[1]]


def _row_order(members, x0, bnd, clu, mib):
    left = sorted([i for i in members if bnd[i] & BND_LEFT], key=lambda i: x0[i])
    right = sorted([i for i in members if (bnd[i] & BND_RIGHT) and not (bnd[i] & BND_LEFT)],
                   key=lambda i: x0[i])
    inset = set(left) | set(right)
    rest = [i for i in members if i not in inset]
    rest.sort(key=lambda i: (clu[i] if clu[i] > 0 else 10 ** 6,
                             mib[i] if mib[i] > 0 else 10 ** 6, x0[i]))
    return left + rest + right


def _heights(rows, area, ws, hs, fixed, W, pre_rng=None):
    """Row heights so that every row exactly spans the canvas.

    A pinned block inside the canvas makes the row skip that x-interval, so the
    row must save the same width elsewhere -- otherwise the row grows past the
    canvas and the bounding box (i.e. the area score) blows up.  The bands and
    the blocked widths are mutually dependent, so two passes are used.
    """
    hrs = [1e-6] * len(rows)
    for _ in range(2):
        y = 0.0
        out = []
        for k, g in enumerate(rows):
            fw = sum(ws[i] for i in g if fixed[i])
            fa = sum(area[i] for i in g if not fixed[i])
            fh = max([hs[i] for i in g if fixed[i]] or [0.0])
            blk = 0.0
            if pre_rng:
                ya, yb = y, y + (hrs[k] if k < len(hrs) else 0.0)
                for (q0, q1, p0, p1) in pre_rng:
                    if q0 < yb - 1e-9 and q1 > ya + 1e-9:
                        blk += max(0.0, min(p1, W) - p0)
            room = W - fw - blk
            hr = max(fh, fa / room) if (fa > 0 and room > 1e-6) else max(fh, 1e-6)
            hr = max(hr, 1e-6)
            out.append(hr)
            y += hr
        hrs = out
    return hrs


def _emit(rows, row_h, area, ws, hs, fixed, bnd, pre_idx, pre_xy, wl, hl):
    n = len(area)
    X = np.zeros(n)
    Y = np.zeros(n)
    WD = np.zeros(n)
    HT = np.zeros(n)
    ycur = 0.0
    for k, g in enumerate(rows):
        hr = row_h[k]
        ya, yb = ycur, ycur + hr
        ycur = yb
        blocked = sorted((pre_xy[i][0], pre_xy[i][0] + wl[i]) for i in pre_idx
                         if pre_xy[i][1] < yb - 1e-9 and pre_xy[i][1] + hl[i] > ya + 1e-9)
        x = 0.0
        for i in g:
            wi = ws[i] if fixed[i] else area[i] / hr
            hi = hs[i] if fixed[i] else hr
            moved = True
            while moved:
                moved = False
                for (a, b) in blocked:
                    if x < b - 1e-9 and x + wi > a + 1e-9:
                        x = b
                        moved = True
            X[i], Y[i], WD[i], HT[i] = x, ya, wi, hi
            x += wi
    for i in pre_idx:
        X[i], Y[i] = float(pre_xy[i][0]), float(pre_xy[i][1])
        WD[i], HT[i] = float(wl[i]), float(hl[i])
    return X, Y, WD, HT, ycur


def _prep_net(b2b, p2b, pins):
    """Numpy views of the nets so the canvas search can score HPWL cheaply."""
    if b2b is None or len(b2b) == 0:
        b = None
    else:
        b = (np.asarray(b2b)[:, 0].astype(np.int64),
             np.asarray(b2b)[:, 1].astype(np.int64),
             np.asarray(b2b)[:, 2].astype(np.float64))
    p = None
    if p2b is not None and len(p2b) and pins is not None and len(pins):
        pp = np.asarray(pins)
        p = (np.asarray(p2b)[:, 0].astype(np.int64),
             np.asarray(p2b)[:, 1].astype(np.int64),
             np.asarray(p2b)[:, 2].astype(np.float64),
             pp[:, 0].astype(np.float64), pp[:, 1].astype(np.float64))
    return b, p


def _hpwl(X, Y, WD, HT, b, p):
    """Weighted HPWL of the emitted layout (same definition as the evaluator)."""
    if b is None and p is None:
        return 0.0
    cx = X + WD / 2.0
    cy = Y + HT / 2.0
    tot = 0.0
    if b is not None:
        ei, ej, ew = b
        ok = (ei >= 0) & (ej >= 0)
        if ok.any():
            tot += float((ew[ok] * (np.abs(cx[ei[ok]] - cx[ej[ok]])
                                    + np.abs(cy[ei[ok]] - cy[ej[ok]]))).sum())
    if p is not None:
        pi, bi, pw, px, py = p
        ok = (bi >= 0) & (pi >= 0) & (pi < len(px))
        if ok.any():
            dx = np.abs(cx[bi[ok]] - px[pi[ok]])
            dy = np.abs(cy[bi[ok]] - py[pi[ok]])
            tot += float((pw[ok] * (dx + dy)).sum())
    return tot


def place(gp, gm, area, cons, wl, hl, pre_xy, dens=0.96, nrows=None, xorder=1,
          b2b=None, p2b=None, pins=None, lam=3.0, select_pool=None, row_order=None,
          share_shapes=None):
    """Build legal positions for one case.

    `area`    (n,) area targets
    `cons`    (n,5) [fixed, preplaced, mib, cluster, boundary]
    `wl`,`hl` (n,) given width/height for fixed-shape and preplaced blocks
    `pre_xy`  {block: (x, y)} pinned blocks
    `lam`     weight of the HPWL term when choosing the canvas shape (0 = pure area)
    Returns positions = [[x, y, w, h], ...].
    """
    n = len(area)
    cons = np.asarray(cons)
    fixed = cons[:, 0] != 0
    pre = cons[:, 1] != 0
    mib = cons[:, 2].astype(int) if cons.shape[1] > 2 else np.zeros(n, int)
    clu = cons[:, 3].astype(int) if cons.shape[1] > 3 else np.zeros(n, int)
    bnd = cons[:, 4].astype(int) if cons.shape[1] > 4 else np.zeros(n, int)

    ws = np.sqrt(area).astype(float)
    hs = ws.copy()
    for i in range(n):
        if (fixed[i] or pre[i]) and wl[i] > 0 and hl[i] > 0:
            ws[i], hs[i] = float(wl[i]), float(hl[i])
    x0, y0 = decode_sp(gp, gm, list(ws), list(hs))
    x0 = np.asarray(x0)
    y0 = np.asarray(y0)

    # Optional shape tie AFTER decoding: never changes the network or the SP.
    if share_shapes is not None:
        mib = share_shapes(mib, fixed, pre, ws, hs, area)
    pre_idx = [i for i in range(n) if pre[i]]
    free = [i for i in range(n) if not pre[i]]
    if not free:
        return [[float(pre_xy[i][0]), float(pre_xy[i][1]), float(wl[i]), float(hl[i])]
                for i in range(n)]

    if pre_idx:
        Wp = max(float(pre_xy[i][0] + wl[i]) for i in pre_idx)
        Hp = max(float(pre_xy[i][1] + hl[i]) for i in pre_idx)
        aspect = min(1.8, max(0.6, Wp / max(Hp, 1e-6))) if len(pre_idx) >= 2 else 1.0
    else:
        Wp = Hp = 0.0
        aspect = 1.0

    A_all = float(sum(area))
    W0 = math.sqrt(max(A_all, 1e-9) / dens * aspect)
    A_est = A_all / dens
    bnet, pnet = _prep_net(b2b, p2b, pins)
    wsum = float(np.asarray(b2b)[:, 2].sum()) if (b2b is not None and len(b2b)) else 0.0
    wsum = max(wsum, 1e-9)
    if xorder and gm is not None:
        xkey = np.empty(n, dtype=float)
        for k, b in enumerate(gm):
            xkey[b] = k
    else:
        xkey = x0

    bottom = [i for i in free if bnd[i] & BND_BOTTOM]
    top = [i for i in free if (bnd[i] & BND_TOP) and not (bnd[i] & BND_BOTTOM)]
    # a left/right block only touches its edge when it is the first / last block
    # of a row, so each row takes at most one of each -> give them their own pool
    anchor = set(bottom) | set(top)
    # MIB members must share a shape, which a row gives for free (equal areas) --
    # so keeping them out of the edge pools (and thus inside the row split) is
    # worth more than the single boundary bit they give up.
    mib_keep = set()
    for g in set(mib.tolist()):
        if g > 0:
            mem = [i for i in range(n) if mib[i] == g]
            if len(mem) > 1:
                mib_keep |= set(mem)
    left_pool = [i for i in free if (bnd[i] & BND_LEFT) and i not in anchor
                 and i not in mib_keep]
    right_pool = [i for i in free if (bnd[i] & BND_RIGHT) and not (bnd[i] & BND_LEFT)
                  and i not in anchor and i not in mib_keep]
    used = set(bottom) | set(top) | set(left_pool) | set(right_pool)
    mid = [i for i in free if i not in used]
    mid = _unit_order(mid, y0, clu, mib)
    grp = [("c", int(clu[i])) if clu[i] > 0 else
           (("m", int(mib[i])) if mib[i] > 0 else ("s", int(i))) for i in mid]
    sep = np.ones(max(1, len(mid) - 1), dtype=bool)
    for k in range(len(mid) - 1):
        sep[k] = grp[k] != grp[k + 1]
    if nrows is None:
        nrows = max(2, int(round(math.sqrt(len(free)))))
    nrows = max(nrows, 2, len(left_pool), len(right_pool))

    pre_rng = [(float(pre_xy[i][1]), float(pre_xy[i][1] + hl[i]),
                float(pre_xy[i][0]), float(pre_xy[i][0] + wl[i])) for i in pre_idx]

    def _assemble(nr):
        nmid = max(1, nr - (1 if bottom else 0) - (1 if top else 0))
        rows = ([list(bottom)] if bottom else []) + \
               [list(c) for c in _balanced(mid, area, nmid, sep) if c] + \
               ([list(top)] if top else [])
        if not rows:
            return None
        has_l = [any(bnd[i] & BND_LEFT for i in g) for g in rows]
        has_r = [any(bnd[i] & BND_RIGHT for i in g) for g in rows]
        rowmy = [float(np.mean([y0[i] for i in g])) for g in rows]
        for pool, flags in ((left_pool, has_l), (right_pool, has_r)):
            for i in sorted(pool, key=lambda k: y0[k]):
                cand = [r for r in range(len(rows)) if not flags[r]] or \
                       list(range(len(rows)))
                r = min(cand, key=lambda r: abs(rowmy[r] - y0[i]))
                flags[r] = True
                rows[r].append(i)
                rowmy[r] = float(np.mean([y0[k] for k in rows[r]]))
        rows = [g for g in rows if g]
        if row_order is not None:
            return [row_order(g, x0 + ws/2, bnd, clu, mib) for g in rows]
        return [_row_order(g, xkey, bnd, clu, mib) for g in rows]

    # ---- search (row count, canvas width) by the emitted bounding box -----
    # Scalar operations in the inner loops are cheaper on Python lists.
    # Keep the original numpy path for an exact v8 / v9a paired comparison.
    fast = row_order is not None and select_pool is not None
    emit_args = (area, ws, hs, fixed)
    if fast:
        emit_args = tuple(a.tolist() for a in emit_args)
    pool = []
    best = None
    for nr in (nrows - 2, nrows - 1, nrows, nrows + 1, nrows + 2):
        if nr < max(2, len(left_pool), len(right_pool)):
            continue
        rows = _assemble(nr)
        if rows is None:
            continue
        widths = np.linspace(0.55, 1.85, 27) * W0
        for W in (widths.tolist() if fast else widths):
            hrs = _heights(rows, *emit_args, W, pre_rng)
            X, Y, WD, HT, Hf = _emit(rows, hrs, *emit_args, bnd,
                                     pre_idx, pre_xy, wl, hl)
            x1 = float((X + WD).max())
            y1 = float((Y + HT).max())
            if pre_idx:
                x1 = max(x1, Wp)
                y1 = max(y1, Hp)
            box = x1 * y1
            if lam > 0 and wsum > 0:
                hp = _hpwl(X, Y, WD, HT, bnet, pnet) / wsum
                score = box / A_est + lam * hp / math.sqrt(A_est)
            else:
                score = box
            if select_pool is not None:
                pool.append((score, rows, X, Y, WD, HT, Hf))
            if best is None or score < best[0]:
                best = (score, W, rows, hrs)
    if select_pool is not None and pool:
        winner = select_pool(pool, area, cons, wl, hl, pre_xy, top, bnet, pnet)
        if winner is not None:
            return winner
    _, W, rows, row_h = best

    X, Y, WD, HT, H_free = _emit(rows, row_h, area, ws, hs, fixed, bnd,
                                 pre_idx, pre_xy, wl, hl)
    return _finish(rows, X, Y, WD, HT, H_free, bnd, pre, top)


def _finish(rows, X, Y, WD, HT, H_free, bnd, pre, top):
    n = len(X)
    x1 = float((X + WD).max())
    y1 = float((Y + HT).max())

    # ---- honour the outer edges ------------------------------------------
    if top and y1 > H_free + 1e-9:                  # lift the top row
        dy = y1 - H_free
        for i in top:
            Y[i] += dy
    for g in rows:                                  # push the row-last right block out
        if not g:
            continue
        i = g[-1]
        if bnd[i] & BND_RIGHT:
            nx = x1 - WD[i]
            clash = any(j != i
                        and min(Y[i] + HT[i], Y[j] + HT[j]) - max(Y[i], Y[j]) > 1e-9
                        and min(nx + WD[i], X[j] + WD[j]) - max(nx, X[j]) > 1e-9
                        for j in range(n))
            if not clash:
                X[i] = nx

    _repair(X, Y, WD, HT, pre)
    return [[float(X[i]), float(Y[i]), float(WD[i]), float(HT[i])] for i in range(n)]


def _repair(X, Y, WD, HT, pre):
    # ---- last-resort overlap repair (rare: ~2 pairs on ~5% of the cases) --
    for _ in range(80):
        x1m = X + WD
        y1m = Y + HT
        OX = np.minimum(x1m[:, None], x1m[None, :]) - np.maximum(X[:, None], X[None, :])
        OY = np.minimum(y1m[:, None], y1m[None, :]) - np.maximum(Y[:, None], Y[None, :])
        M = (OX > 1e-9) & (OY > 1e-9)
        np.fill_diagonal(M, False)
        M = np.triu(M, 1)
        if not M.any():
            break
        ii, jj = np.nonzero(M)
        k = int(np.argmax(OX[ii, jj] * OY[ii, jj]))
        i, j = int(ii[k]), int(jj[k])
        ox, oy = float(OX[i, j]), float(OY[i, j])
        a, b = (i, j) if not pre[i] else (j, i)
        if pre[a] and pre[b]:
            break
        if ox <= oy:
            X[a] = X[b] + WD[b] + 1e-6 if X[a] >= X[b] else X[b] - WD[a] - 1e-6
        else:
            Y[a] = Y[b] + HT[b] + 1e-6 if Y[a] >= Y[b] else Y[b] - HT[a] - 1e-6

    # ---- fallback: shove the offender past everything it can collide with --
    for _ in range(4):
        x1m = X + WD
        y1m = Y + HT
        OX = np.minimum(x1m[:, None], x1m[None, :]) - np.maximum(X[:, None], X[None, :])
        OY = np.minimum(y1m[:, None], y1m[None, :]) - np.maximum(Y[:, None], Y[None, :])
        M = np.triu((OX > 1e-9) & (OY > 1e-9), 1)
        if not M.any():
            break
        ii, jj = np.nonzero(M)
        moved = False
        for i, j in zip(ii.tolist(), jj.tolist()):
            a = i if not pre[i] else (j if not pre[j] else None)
            if a is None:
                continue
            band = (np.minimum(Y + HT, Y[a] + HT[a]) - np.maximum(Y, Y[a])) > 1e-9
            band[a] = False
            if band.any():
                X[a] = float((X[band] + WD[band]).max()) + 1e-6
            moved = True
        if not moved:
            break
