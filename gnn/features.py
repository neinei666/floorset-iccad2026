"""Input features for the relation GNN.

Everything here is computable from the *inputs* of a test case only (area
targets, connectivity, pin positions, constraints) -- no ground truth leaks in.

The single most informative signal is the pin centroid of a block: it correlates
0.98 (x) / 0.97 (y) with the ground-truth centre on the 65% of blocks that have
pins.  The remaining 35% are filled in by one round of graph smoothing and then
by the message passing itself.
"""
from __future__ import annotations

import numpy as np

NODE_DIM = 21
AUX_DIM = 3          # [b2b weight, common neighbours / n, pin-centroid distance]

BND_LEFT, BND_RIGHT, BND_TOP, BND_BOTTOM = 1, 2, 4, 8


def _np(t):
    return np.asarray(t.detach().cpu() if hasattr(t, "detach") else t, dtype=np.float64)


def case_features(area, b2b, p2b, pins, cons, knn=6):
    """node (n,F), b2b edges, kNN edges and per-pair auxiliary quantities."""
    a = _np(area)
    n = len(a)
    total = float(a.sum()) + 1e-9
    c = _np(cons) if cons is not None else np.zeros((n, 5))
    if c.ndim == 1:
        c = c.reshape(n, -1)

    b2 = _np(b2b) if b2b is not None else np.zeros((0, 3))
    if b2.ndim == 1:
        b2 = b2.reshape(-1, 3)
    p2 = _np(p2b) if p2b is not None else np.zeros((0, 3))
    if p2.ndim == 1:
        p2 = p2.reshape(-1, 3)
    pp = _np(pins) if pins is not None else np.zeros((0, 2))
    if pp.ndim == 1:
        pp = pp.reshape(-1, 2)

    # ---- pin centroids ---------------------------------------------------
    pcx = np.zeros(n)
    pcy = np.zeros(n)
    pw = np.zeros(n)
    npin = np.zeros(n)
    for p, b, wt in p2:
        p, b = int(p), int(b)
        if 0 <= b < n and 0 <= p < len(pp) and wt > 0:
            pcx[b] += wt * pp[p, 0]
            pcy[b] += wt * pp[p, 1]
            pw[b] += wt
            npin[b] += 1
    hasp = pw > 0
    pcx[hasp] /= pw[hasp]
    pcy[hasp] /= pw[hasp]

    if len(pp):
        lo = pp.min(axis=0)
        hi = pp.max(axis=0)
    else:
        lo = np.zeros(2)
        hi = np.ones(2)
    span = np.maximum(hi - lo, 1e-9)
    nx = np.clip((pcx - lo[0]) / span[0], -0.5, 1.5)
    ny = np.clip((pcy - lo[1]) / span[1], -0.5, 1.5)
    diag = float(np.hypot(span[0], span[1])) + 1e-9
    pdist = np.hypot(pcx - (lo[0] + span[0] / 2), pcy - (lo[1] + span[1] / 2)) / diag

    # ---- b2b topology ----------------------------------------------------
    ei = b2[:, 0].astype(np.int64)
    ej = b2[:, 1].astype(np.int64)
    ew = b2[:, 2].astype(np.float64)
    ok = (ei >= 0) & (ej >= 0) & (ei < n) & (ej < n) & (ei != ej)
    ei, ej, ew = ei[ok], ej[ok], ew[ok]
    deg = np.zeros(n)
    wsum = np.zeros(n)
    np.add.at(deg, ei, 1)
    np.add.at(deg, ej, 1)
    np.add.at(wsum, ei, ew)
    np.add.at(wsum, ej, ew)
    tw = max(1e-9, float(wsum.sum()) / 2.0)

    A = np.zeros((n, n))
    A[ei, ej] = 1.0
    A[ej, ei] = 1.0
    comm = A @ A.T
    np.fill_diagonal(comm, 0)

    # one round of smoothing, used both as a feature and as a kNN metric
    smx = pcx.copy()
    smy = pcy.copy()
    if len(ei):
        cnt = np.zeros(n)
        ax = np.zeros(n)
        ay = np.zeros(n)
        for s, t, ww in zip(ei, ej, ew):
            if hasp[t]:
                ax[s] += ww * pcx[t]
                ay[s] += ww * pcy[t]
                cnt[s] += ww
            if hasp[s]:
                ax[t] += ww * pcx[s]
                ay[t] += ww * pcy[s]
                cnt[t] += ww
        fill = (~hasp) & (cnt > 0)
        smx[fill] = ax[fill] / cnt[fill]
        smy[fill] = ay[fill] / cnt[fill]
        both = cnt > 0
        smx[both] = 0.5 * smx[both] + 0.5 * (ax[both] / cnt[both])
        smy[both] = 0.5 * smy[both] + 0.5 * (ay[both] / cnt[both])
    snx = np.clip((smx - lo[0]) / span[0], -0.5, 1.5)
    sny = np.clip((smy - lo[1]) / span[1], -0.5, 1.5)

    # ---- node features ---------------------------------------------------
    clu = c[:, 3].astype(np.int64) if c.shape[1] > 3 else np.zeros(n, dtype=np.int64)
    mib = c[:, 2].astype(np.int64) if c.shape[1] > 2 else np.zeros(n, dtype=np.int64)
    fixed = (c[:, 0] != 0).astype(np.float64) if c.shape[1] > 0 else np.zeros(n)
    pre = (c[:, 1] != 0).astype(np.float64) if c.shape[1] > 1 else np.zeros(n)
    bnd = c[:, 4].astype(np.int64) if c.shape[1] > 4 else np.zeros(n, dtype=np.int64)
    csize = np.zeros(n)
    for g in np.unique(clu):
        if g > 0:
            csize[clu == g] = (clu == g).sum()
    msize = np.zeros(n)
    for g in np.unique(mib):
        if g > 0:
            msize[mib == g] = (mib == g).sum()

    with np.errstate(divide="ignore"):
        la = np.log(np.maximum(a, 1e-9))
    F = np.stack([
        (la - np.log(max(total / max(n, 1), 1e-9))) / 3.0,
        np.sqrt(a) / np.sqrt(max(total, 1e-9)),
        (bnd & BND_LEFT) > 0,
        (bnd & BND_RIGHT) > 0,
        (bnd & BND_TOP) > 0,
        (bnd & BND_BOTTOM) > 0,
        fixed,
        pre,
        csize / max(n, 1),
        msize / max(n, 1),
        (clu > 0).astype(float),
        (mib > 0).astype(float),
        hasp.astype(float),
        npin / max(1.0, npin.max()),
        nx,
        ny,
        pdist,
        deg / max(n, 1),
        wsum / tw,
        snx,
        sny,
    ], axis=1).astype(np.float32)

    # ---- graphs ----------------------------------------------------------
    e_b2b = np.stack([ei, ej], axis=1).astype(np.int64) if len(ei) else np.zeros((0, 2), np.int64)
    v_b2b = ew.astype(np.float32)
    # bidirectional message passing edges
    src = np.concatenate([ei, ej]) if len(ei) else np.zeros(0, np.int64)
    dst = np.concatenate([ej, ei]) if len(ei) else np.zeros(0, np.int64)
    edge = np.stack([src, dst], axis=1).astype(np.int64) if len(src) else np.zeros((0, 2), np.int64)
    if len(v_b2b):
        one = np.stack([v_b2b, v_b2b, np.ones_like(v_b2b)], axis=1).astype(np.float32)
        ef = np.concatenate([one, one], axis=0)          # one row per direction
    else:
        ef = np.zeros((0, 3), np.float32)

    # kNN graph in (smoothed) pin-centroid space
    kk = min(knn, max(1, n - 1))
    pos = np.stack([snx, sny], axis=1)
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nbr = np.argsort(d2, axis=1)[:, :kk]
    ks = np.repeat(np.arange(n), kk)
    kd = nbr.reshape(-1)
    kedge = np.stack([ks, kd], axis=1).astype(np.int64)
    kdist = np.sqrt(d2[ks, kd]).astype(np.float32)
    kf = np.stack([1.0 / (1.0 + kdist), kdist, np.zeros_like(kdist)], axis=1).astype(np.float32)

    edge = np.concatenate([edge, kedge], axis=0)
    ef = np.concatenate([ef, kf], axis=0)

    # ---- per-pair auxiliary quantities -----------------------------------
    bw_map = {}
    for s, t, ww in zip(ei, ej, ew):
        bw_map[(min(s, t), max(s, t))] = bw_map.get((min(s, t), max(s, t)), 0.0) + ww

    return dict(n=n, node=F, edge=edge.astype(np.int64), efeat=ef,
                b2b_edge=e_b2b, b2b_w=v_b2b, comm=comm, bw_map=bw_map,
                clu=clu, mib=mib, pnx=nx, pny=ny, pdist=pdist,
                maxw=max(1e-9, max(bw_map.values()) if bw_map else 1.0))


def pair_aux(feat, I, J):
    """(P, AUX_DIM) auxiliary pair features that do not fit in node features."""
    n = feat["n"]
    bw_map = feat["bw_map"]
    bw = np.array([bw_map.get((i, j), 0.0) for i, j in zip(I.tolist(), J.tolist())],
                  dtype=np.float32)
    bw /= feat["maxw"]
    comm = feat["comm"][I, J] / max(n, 1)
    dx = np.abs(feat["pnx"][I] - feat["pnx"][J])
    dy = np.abs(feat["pny"][I] - feat["pny"][J])
    d = np.sqrt(dx * dx + dy * dy).astype(np.float32)
    return np.stack([bw, comm.astype(np.float32), d], axis=1)
