"""LP compaction with optional changes to the separation axis near corners."""

import numpy as np
from scipy.optimize import linprog
from refit import Rows, wire, center


def relations(pos, cons, A, E, flip=(), pairs=None):
    n = len(pos)
    x, y, w, h = pos.T
    r = x + w
    t = y + h
    dx = x[None, :] - r[:, None]
    dy = y[None, :] - t[:, None]
    # Each pair gets one separating axis. Remove redundant inequalities.
    sx = np.maximum(dx, dx.T)
    sy = np.maximum(dy, dy.T)
    H = (dx >= -1e-8) & (sx >= sy)
    V = (dy >= -1e-8) & (sx < sy)
    for i, j, ax in flip:
        H[i, j] = H[j, i] = V[i, j] = V[j, i] = False
        change, gap = (V, dy) if ax == 0 else (H, dx)
        if gap[i, j] >= gap[j, i]:
            change[i, j] = True
        else:
            change[j, i] = True
    for axis, adj in enumerate((H, V)):
        reach = adj.copy()
        for k in range(n):
            reach |= reach[:, k, None] & reach[None, k, :]
        keep = adj & ~(adj @ reach)
        i, j = np.nonzero(keep)
        if pairs is not None:
            pairs.extend(zip(i, j, [axis] * len(i)))
        A.add([4 * i + axis + 2, 4 * j + axis], [1, -1], 0)
    # Keep the same connected components via a spanning forest.
    clu = cons[:, 3]
    ids = np.arange(n)
    for axis, d, other in ((0, dx, sy), (1, dy, sx)):
        i, j = np.nonzero(
            (np.abs(d) < 1e-8) & (other < -1e-8) & (clu[:, None] > 0) & (clu[:, None] == clu[None, :])
        )
        if len(i) == 0:
            continue
        chosen = []
        for k in np.argsort(other[i, j]):
            l, m = ids[i[k]], ids[j[k]]
            if l != m:
                chosen.append(k)
                ids[ids == l] = m
        i, j = i[chosen], j[chosen]
        if not len(i):
            continue
        E.add([4 * i + 2 + axis, 4 * j + axis], [1, -1], 0)
        u = 1 - axis
        A.add([4 * i + u, 4 * j + u + 2], [1, -1], -1e-4)
        A.add([4 * j + u, 4 * i + u + 2], [1, -1], -1e-4)


def one_step(pos, cons, area, net, anchor=2.0, slack=None, flip=(), dual=None):
    n = len(pos)
    left = 4 * np.arange(n)
    W, H = 4 * n, 4 * n + 1
    x, y, w, h = pos.T
    r, t = x + w, y + h
    width, height = r.max(), t.max()
    old = wire(pos, net)
    A, E = Rows(), Rows()
    pairs = [] if dual is not None else None
    relations(pos, cons, A, E, flip, pairs)
    A.add([left + 2, W], [1, -1], 0)
    A.add([left + 3, H], [1, -1], 0)
    fixed, pre, mib, _, b = cons.astype(int).T
    ip = np.where(pre)[0]
    hard = (fixed != 0) | (pre != 0)
    ih = np.where(hard)[0]
    for ax, values in enumerate((w, h)):
        E.add([left[ih] + ax + 2, left[ih] + ax], [1, -1], values[ih])
        E.add([left[ip] + ax], [1], pos[ip, ax])
    for group in np.unique(mib[mib > 0]):
        ii = np.where(mib == group)[0]
        for a in [0, 1]:
            E.add(
                [left[ii[1:]] + 2 + a, left[ii[1:]] + a, left[ii[0]] + 2 + a, left[ii[0]] + a],
                [1, -1, -1, 1],
                0,
            )
    for bit, ax, gap, border in [
        (1, 0, x, None),
        (8, 1, y, None),
        (2, 2, width - r, W),
        (4, 3, height - t, H),
    ]:
        ii = np.where(((b & bit) != 0) & (np.abs(gap) < 1.0e-6))[0]
        if border is None:
            E.add([left[ii] + ax], [1], 0)
        else:
            E.add([left[ii] + ax, border], [1, -1], 0)
    # Inner piecewise linear approximation to .99006 A <= wh <= 1.0098 A.
    s = ~hard
    l = left[s]
    h0 = area[s] / w[s]
    ratio = h0 / w[s]
    A.add([l + 3, l + 1, l + 2, l], [1, -1, 1.0098 * ratio, -1.0098 * ratio], 2 * 1.0098 * h0)
    limits = (0.85, 0.93, 0.97, 1.0, 1.03, 1.07, 1.15)
    for a1, a2 in zip(limits, limits[1:]):
        z = 0.99006 / (a1 * a2)
        A.add([l + 1, l + 3, l, l + 2], [1, -1, z * ratio, -z * ratio], -z * (a1 + a2) * h0)
    A.add([l, l + 2], [1, -1], -limits[0] * w[s])
    A.add([l + 2, l], [1, -1], limits[-1] * w[s])
    i, j, weight, pins = net
    centers = center(pos, pins)
    # Linearize far edges, and use epigraphs on nearby/important edges.
    c = np.zeros(H + 1)
    c[W] = old / width
    c[H] = old / height
    for bit, ax, border in [(2, r, W), (4, t, H)]:
        if len(ip):
            m = ax[ip].max()
            if np.any(((b[ip] & bit) != 0) & (np.abs(ax[ip] - m) < 1e-6)) and ax.max() > m + 1e-6:
                c[border] *= anchor
    if slack is not None:
        # Linearized cost of exceeding the available envelope area.
        target, weight_box = slack
        c[[W, H]] -= np.array([old / width, old / height]) * (1 - weight_box)
        A.add([W, H, len(c)], [1 / width, 1 / height, -1], 1 + target / (width * height))
        c = np.r_[c, old * (1.1 - weight_box)]
    for axis in [0, 1]:
        diff = centers[i, axis] - centers[j, axis]
        k = min(len(i), n // 2)
        active = np.zeros(len(i), bool)
        if k:
            active[np.argpartition(weight / (0.5 + np.abs(diff)), -k)[-k:]] = True
        signed = np.where(active, 0, np.sign(diff) * weight * 0.5)
        g = np.bincount(i, signed, minlength=n)[:n] - np.bincount(j, signed, minlength=n)[:n]
        c[left + axis] += g
        c[left + axis + 2] += g
        for ispin in (False, True):
            sel = active & ((j >= n) == ispin)
            if not sel.any():
                continue
            a = left[i[sel]] + axis
            z = len(c) + np.arange(len(a))
            if ispin:
                rhs = pins[j[sel] - n, axis]
                A.add([a, a + 2, z], [0.5, 0.5, -1], rhs)
                A.add([a, a + 2, z], [-0.5, -0.5, -1], -rhs)
            else:
                q = left[j[sel]] + axis
                A.add([a, a + 2, q, q + 2, z], [0.5, 0.5, -0.5, -0.5, -1], 0)
                A.add([a, a + 2, q, q + 2, z], [-0.5, -0.5, 0.5, 0.5, -1], 0)
            c = np.r_[c, weight[sel]]
    if old < 1e-12:
        return None
    result = linprog(c * 1e4 / old, *A.matrix(len(c)), *E.matrix(len(c)), method="highs-ds")
    if not result.success:
        return None
    edges = np.rint(result.x[:W].reshape(-1, 4) * 2**20) / 2**20
    edges[:, 2:] -= edges[:, :2]
    if dual is not None:
        # Rank near-corner separations by LP shadow price per distance
        # needed to separate on the other axis.
        for (a, b, ax), price in zip(pairs, result.ineqlin.marginals):
            if price >= -0.01 or (cons[a, 3] > 0 and cons[a, 3] == cons[b, 3]):
                continue
            u = 1 - ax
            gap = min(
                edges[a, u] + edges[a, u + 2] - edges[b, u], edges[b, u] + edges[b, u + 2] - edges[a, u]
            )
            if -0.01 <= gap <= 6.0:
                dual.append((price / (0.7 + gap), (a, b, ax)))
        dual.sort()
    return edges


def squeeze(start, cons, area, net, score, steps=15):
    hard = (cons[:, :2] != 0).any(axis=1)
    target = (area[~hard].sum() + start[hard, 2:].prod(axis=1).sum()) / 0.966
    best = start
    value = score(best)
    seen = set()
    ranked = []
    for k in range(steps):
        flip = []
        if k > 2 and ranked:
            for _, key in ranked:
                if key not in seen:
                    flip = [key]
                    seen.add(key)
                    break
        if k > 2 and not flip:
            break
        q = best
        for turn in range(3 if flip else 1):
            dual = []
            q = one_step(q, cons, area, net, 5, (target, 0.12), flip if turn == 0 else (), dual)
            if q is None:
                break
            s = score(q)
            if s < value - 1.0e-10:
                best = q
                value = s
                ranked = dual
            elif not flip and not ranked:
                ranked = dual
            if s > value * 1.004:
                break
    return best
