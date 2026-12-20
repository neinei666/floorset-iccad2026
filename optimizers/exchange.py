"""Exchange soft rectangles with similar area, using incident net costs."""

import numpy as np
from refit import center, wire, one_step


def changes(pos, cons, area, net):
    n = len(pos)
    i, j, wt, pins = net
    coords = center(pos, pins)
    db = np.zeros((n, len(coords)))
    np.add.at(db, (i, j), wt)
    b = j < n
    np.add.at(db, (j[b], i[b]), wt[b])
    dist = np.abs(coords[:n, None, 0] - coords[None, :, 0]) + np.abs(
        coords[:n, None, 1] - coords[None, :, 1]
    )
    # Edges between the exchanged blocks have unchanged length.
    cost = db @ dist.T
    diff = cost - cost.diagonal()[:, None] + db[:, :n] * dist[:, :n]
    valid = (cons[:, :3] == 0).all(axis=1)
    can = (
        (cons[:, 3, None] == cons[None, :, 3])
        & valid[:, None]
        & valid[None, :]
        & (cons[:, 4, None] == cons[None, :, 4])
    )
    delta = (diff + diff.T) / max(1.0e-12, wire(pos, net))
    size = np.abs(np.log(area[:, None] / area[None, :]))
    delta += 0.0015 * size
    u, v = np.nonzero(np.triu(can & (size < 0.82) & (delta < -1.0e-5), 1))
    order = np.argsort(delta[u, v])
    return list(zip(u[order], v[order]))


def exchange(start, cons, area, net, score, steps=12):
    best = start
    value = score(start)
    queue = changes(start, cons, area, net)
    tried = set()
    for turn in range(steps):
        if not queue:
            break
        choices = []
        taken = set()
        batch = (2, 1, 1)[min(turn, 2)]
        for i, j in queue:
            if i in taken or j in taken or (batch == 1 and (i, j) in tried):
                continue
            choices.append((i, j))
            taken.update((i, j))
            if len(choices) == batch:
                break
        if not choices:
            break
        if len(choices) == 1:
            tried.add(choices[0])
        trial = best.copy()
        for i, j in choices:
            trial[[i, j]] = trial[[j, i]]
        accepted = False
        for _ in range(3):
            trial = one_step(trial, cons, area, net, 4)
            if trial is None:
                break
            s = score(trial)
            if s < value - 1.0e-9:
                best = trial
                value = s
                accepted = True
            if s > value * 1.006:
                break
        if accepted:
            queue = changes(best, cons, area, net)
    return best
