"""Topology-preserving, sequential linear optimization of rectangle sides."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from v9a_rerank import overlaps, violations


class Rows:
    def __init__(self):
        self.idx = []
        self.val = []
        self.b = []

    def add(self, index, coeff, rhs):
        b = np.atleast_1d(rhs).astype(float)
        d = np.broadcast_arrays(*index, *coeff, b)
        n = len(index)
        self.idx.append(np.stack(d[:n], axis=1))
        self.val.append(np.stack(d[n:-1], axis=1))
        self.b.append(d[-1])

    def matrix(self, size):
        ii, jj, vv = [], [], []
        offset = 0
        for col, val in zip(self.idx, self.val):
            r, c = col.shape
            ii.append(np.arange(offset, offset + r).repeat(c))
            offset += r
            jj.append(col.ravel())
            vv.append(val.ravel())
        return coo_matrix(
            (np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), shape=(offset, size)
        ).tocsr(), np.concatenate(self.b)


def relations(pos, cons, A, E):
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
    for axis, adj in enumerate((H, V)):
        reach = adj.copy()
        for k in range(n):
            reach |= reach[:, k, None] & reach[None, k, :]
        keep = adj & ~(adj @ reach)
        i, j = np.nonzero(keep)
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


def net_arrays(b, p, t, n):
    def get(a, lim):
        a = np.asarray(a, dtype=float).reshape(-1, 3)
        ii, jj, wt = a.T
        ok = (ii >= 0) & (jj >= 0) & (ii < lim) & (jj < n) & (wt > 0)
        return ii[ok].astype(int), jj[ok].astype(int), wt[ok]

    u, v, wb = get(b, n)
    a, c, wp = get(p, len(t))
    return np.r_[v, c], np.r_[u, a + n], np.r_[wb, wp], np.asarray(t, float).reshape(-1, 2)


def center(pos, pins):
    return np.vstack((pos[:, :2] + pos[:, 2:] * 0.5, pins))


def wire(pos, net):
    i, j, weight, t = net
    z = center(pos, t)
    return weight @ (np.abs(z[i] - z[j]).sum(1))


def one_step(pos, cons, area, net, anchor=2.0):
    n = len(pos)
    left = 4 * np.arange(n)
    W, H = 4 * n, 4 * n + 1
    x, y, w, h = pos.T
    r, t = x + w, y + h
    width, height = r.max(), t.max()
    old = wire(pos, net)
    A, E = Rows(), Rows()
    relations(pos, cons, A, E)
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
    # Inner piecewise linear approximation to .9902 A <= wh <= 1.0098 A.
    s = ~hard
    l = left[s]
    h0 = area[s] / w[s]
    ratio = h0 / w[s]
    A.add([l + 3, l + 1, l + 2, l], [1, -1, 1.0098 * ratio, -1.0098 * ratio], 2 * 1.0098 * h0)
    limits = (0.76, 0.88, 1.0, 1.12, 1.24)
    for a1, a2 in zip(limits, limits[1:]):
        z = 0.9902 / (a1 * a2)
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
    return edges


def refine(start, cons, area, net, count=3, anchor=2.0):
    h0 = wire(start, net)
    a0 = np.prod((start[:, :2] + start[:, 2:]).max(axis=0))
    locked = (cons[:, 0] != 0) | (cons[:, 1] != 0)
    pre = cons[:, 1] != 0

    def score(p):
        box, bb, gg, mm, denom = violations(*p.T[:, None, :], cons)
        return (wire(p, net) / max(1e-12, h0) + box[0] / a0) * np.exp(
            2 * (bb[0] + gg[0] + mm[0]) / denom
        )

    best = start
    value = score(best)
    current = start
    for _ in range(count):
        out = one_step(current, cons, area, net, anchor)
        if out is None:
            break
        if (
            not np.isfinite(out).all()
            or (out[:, :2] < 0).any()
            or (out[:, 2:] <= 0).any()
            or not np.array_equal(start[pre], out[pre])
            or not np.array_equal(start[locked, 2:], out[locked, 2:])
            or np.any(np.abs(out[:, 2] * out[:, 3] - area)[~locked] > 0.01 * area[~locked])
            or overlaps(*out.T[:, None, :]).any()
        ):
            break
        q = score(out)
        if q < value - 1e-10:
            best, value = out, q
        if np.max(np.abs(out - current)) < 1.0e-5:
            break
        current = out
    return best
