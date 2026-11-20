"""Test the simple (classic) B*-tree placement rule against GT layouts."""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import glob
import numpy as np
import torch


def decode(tree, w, h, n):
    parent = [-1] * n; left = [-1] * n; right = [-1] * n
    for p, c, is_r in tree:
        parent[c] = p
        if is_r == 0:
            left[p] = c
        else:
            right[p] = c
    root = [i for i in range(n) if parent[i] == -1][0]
    pos = [None] * n
    stack = [(root, 0.0, 0.0)]
    while stack:
        node, x, y = stack.pop()
        pos[node] = (x, y)
        if left[node] != -1:
            stack.append((left[node], x + w[node], y))
        if right[node] != -1:
            stack.append((right[node], x, y + h[node]))
    return np.array(pos), root


def overlap_count(pos, w, h, n):
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            ox = min(pos[i][0] + w[i], pos[j][0] + w[j]) - max(pos[i][0], pos[j][0])
            oy = min(pos[i][1] + h[i], pos[j][1] + h[j]) - max(pos[i][1], pos[j][1])
            if ox > 1e-9 and oy > 1e-9:
                c += 1
    return c


files = sorted(glob.glob(str(_PROJ / "FloorSet" / "LiteTensorData" / "worker_0" / "layouts*.th")))
d = torch.load(files[0])
exact = 0
tot = 0
for k in range(6):
    tree = d[4][k].numpy().astype(int)
    fp = d[5][k].numpy().astype(float)
    n = fp.shape[0]
    w, h = fp[:, 0].copy(), fp[:, 1].copy()
    pos, root = decode(tree, w, h, n)
    ref = fp[:, 2:4]
    err = np.abs(pos - ref)
    print("layout %d: n=%d maxerr=%.1f meanerr=%.2f exact=%d/%d overlaps=%d bbox_err=%.1f"
          % (k, n, err.max(), err.mean(), int((err < 1e-6).all(1).sum()), n,
             overlap_count(pos, w, h, n),
             abs(max(pos[:, 0] + w) * max(pos[:, 1] + h) - max(ref[:, 0] + w) * max(ref[:, 1] + h))))
