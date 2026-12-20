import numpy as np
from v9a_rerank import overlaps, violations


def alternate(start, cons, area, b, p, t, search, transpose=True, steps=11000, factor=1.0, blend=0.5):
    n = len(start)
    orient = [1, 0, 3, 2] if transpose else [0, 1, 2, 3]
    pos = start[:, orient].copy()
    cons = cons.copy().astype(int)
    if transpose:
        m = cons[:, 4]
        cons[:, 4] = ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
        t = np.ascontiguousarray(t[:, ::-1])
    centers = pos[:, :2] + pos[:, 2:] / 2
    a, k, wt = p.T
    ok = (a >= 0) & (k >= 0) & (wt > 0) & (a < len(t)) & (k < n)
    a, k, wt = a[ok].astype(int), k[ok].astype(int), wt[ok]
    total = np.bincount(k, weights=wt, minlength=n)
    for ax in (0, 1):
        z = np.bincount(k, weights=wt * t[a, ax], minlength=n)
        has = total > 0
        centers[has, ax] = (1 - blend) * centers[has, ax] + blend * z[has] / total[has]
    W, H = (pos[:, :2] + pos[:, 2:]).max(0)
    free = np.flatnonzero(cons[:, 1] == 0)
    mask = cons[:, 4]
    middle = [i for i in free if not mask[i]]
    base = [i for i in free if mask[i] & 8]
    top = [i for i in free if mask[i] & 4 and not mask[i] & 8]
    ls = [i for i in free if mask[i] & 1 and not mask[i] & 12]
    rs = [i for i in free if mask[i] & 2 and not mask[i] & 13]
    groups = max(1, round(factor * np.sqrt(len(free) * H / W)) - bool(base) - bool(top))
    ordered = sorted(middle, key=lambda i: centers[i, 1])
    rows = (
        ([base] if base else [])
        + [list(a) for a in np.array_split(ordered, groups) if len(a)]
        + ([top] if top else [])
    )
    if not rows:
        return start
    gy = [sum(centers[i, 1] for i in g) / len(g) for g in rows]
    for side, ids in [(1, ls), (2, rs)]:
        avail = [k for k, r in enumerate(rows) if not any(mask[i] & side for i in r)]
        for i in sorted(ids, key=lambda i: centers[i, 1]):
            target = min(avail or range(len(rows)), key=lambda k: abs(gy[k] - centers[i, 1]))
            if avail:
                avail.remove(target)
            rows[target].append(i)
    for r in rows:
        r.sort(key=lambda i: (-1 if mask[i] & 1 else 1 if mask[i] & 2 else 0, centers[i, 0]))
    encoded = np.asarray([i for r in rows for i in [len(r), *r]], dtype=np.int32)
    data = np.ascontiguousarray(np.column_stack((area, cons, pos)))
    out = np.empty_like(pos)
    ok = search(n, len(rows), steps, data, encoded, len(b), b, len(p), p, len(t), t, out)
    if (
        not ok
        or not np.isfinite(out).all()
        or (out[:, :2] < 0).any()
        or (out[:, 2:] <= 0).any()
        or overlaps(*out.T[:, None, :]).any()
    ):
        return start
    return out[:, orient].copy()
