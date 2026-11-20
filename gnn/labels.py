"""Pairwise relation labels and importance weights, derived from a GT layout.

Every unordered block pair ends up in exactly one of four classes, because a
sequence pair always orders the pair in Gamma+ and in Gamma-:

    (i<j in Gamma+, i<j in Gamma-)  ->  i LEFT  of j     class 0
    (i<j in Gamma+, j<i in Gamma-)  ->  i BELOW     j     class 1
    (j<i in Gamma+, i<j in Gamma-)  ->  j BELOW     i     class 2
    (j<i in Gamma+, j<i in Gamma-)  ->  j LEFT      i     class 3

The relative geometry decides how *important* the class is:

    side by side (x disjoint, y overlapping)   the class is forced by the layout
    stacked      (y disjoint, x overlapping)   the class is forced by the layout
    diagonal     (disjoint on both axes)       the class is a topological artefact

Diagonal pairs therefore get a tiny weight: the ground truth does contain them
(they are implied by the transitive closure), but a different valid SP may order
them differently without changing the geometry.  This is what keeps the loss
away from arbitrary supervision.
"""
from __future__ import annotations

import numpy as np

import common as C


def relation_matrices(x, y, w, h):
    """Boolean n x n matrices H[i,j] = 'i left of j', V[i,j] = 'i below j'."""
    x1 = np.asarray(x) + np.asarray(w)
    y1 = np.asarray(y) + np.asarray(h)
    x = np.asarray(x)
    y = np.asarray(y)
    ox = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x[:, None], x[None, :])
    oy = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y[:, None], y[None, :])
    sep_x = np.maximum(x[:, None] - x1[None, :], x[None, :] - x1[:, None])
    sep_y = np.maximum(y[:, None] - y1[None, :], y[None, :] - y1[:, None])
    H = (oy > 1e-9) & (x1[:, None] <= x[None, :] + 1e-9)
    V = (ox > 1e-9) & (y1[:, None] <= y[None, :] + 1e-9)
    np.fill_diagonal(H, False)
    np.fill_diagonal(V, False)
    sep_x = np.maximum(sep_x, 0.0)
    sep_y = np.maximum(sep_y, 0.0)
    return H, V, sep_x, sep_y


def _edges(mat):
    a, b = np.nonzero(mat)
    return list(zip(a.tolist(), b.tolist()))


def sp_from_matrices(H, V):
    n = H.shape[0]
    Hl, Vl = _edges(H), _edges(V)
    gp = C.topo(n, Hl + Vl)
    gm = C.topo(n, Hl + [(b, a) for (a, b) in Vl])
    return gp, gm


def reach_mask(n, H, V, order):
    """Transitive closure of H u V as a boolean n x n 'i reaches j' matrix."""
    reach = C.bitset_closure(n, _edges(H) + _edges(V), order)
    out = np.zeros((n, n), dtype=bool)
    for i in range(n):
        r = reach[i]
        while r:
            low = r & -r
            out[i, low.bit_length() - 1] = True
            r ^= low
    return out


def case_labels(x, y, w, h, cons, return_sp=False):
    """Per-pair class / weight for one ground-truth layout.

    Returns a dict with I, J (canonical i<j), cls (P,), weight (P,), gp, gm, or
    None when the extracted sequence pair is cyclic (should not happen).
    """
    n = len(x)
    if n < 2:
        return None
    H, V, sep_x, sep_y = relation_matrices(x, y, w, h)
    gp, gm = sp_from_matrices(H, V)
    if gp is None or gm is None:
        return None
    I, J, cls, _, _ = C.pair_orders(gp, gm, n)

    reach = reach_mask(n, H, V, gp)
    side = H | H.T
    stack = V | V.T
    wgt = np.full(len(I), 0.3, dtype=np.float32)          # diagonal default

    scale = max(1e-9, 2.0 * float(np.sqrt(np.mean(np.asarray(w) * np.asarray(h)))))
    gx = sep_x[I, J]
    gy = sep_y[I, J]
    hsel = side[I, J]
    vsel = stack[I, J]
    wgt[hsel] = 6.0 + 4.0 * np.exp(-gx[hsel] / scale)
    wgt[vsel] = 6.0 + 4.0 * np.exp(-gy[vsel] / scale)

    # same cluster / same MIB multipliers
    clu = cons[:, 3].astype(np.int64)
    mib = cons[:, 2].astype(np.int64)
    same_clu = (clu[I] == clu[J]) & (clu[I] > 0)
    same_mib = (mib[I] == mib[J]) & (mib[I] > 0)
    wgt[same_clu] *= 1.5
    wgt[same_mib] *= 1.3

    # boundary-direction match: a relation that agrees with a forced edge is worth more
    bnd = cons[:, 4].astype(np.int64)
    L, R, T, B = 1, 2, 4, 8
    match = np.zeros(len(I), dtype=bool)
    match |= (cls == 0) & (((bnd[I] & L) > 0) | ((bnd[J] & R) > 0))
    match |= (cls == 3) & (((bnd[J] & L) > 0) | ((bnd[I] & R) > 0))
    match |= (cls == 1) & (((bnd[I] & B) > 0) | ((bnd[J] & T) > 0))
    match |= (cls == 2) & (((bnd[J] & B) > 0) | ((bnd[I] & T) > 0))
    wgt[match] *= 1.5

    out = dict(I=I, J=J, cls=cls.astype(np.int8), weight=wgt,
               implied=(reach[I, J] | reach[J, I]), gp=gp, gm=gm,
               kind=np.where(hsel, 2, np.where(vsel, 1, 0)).astype(np.int8))
    if return_sp:
        return out
    out.pop("gp")
    out.pop("gm")
    return out
