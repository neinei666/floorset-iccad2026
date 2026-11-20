"""Check whether the provided B*-tree decodes back to the provided fp layout (w,h,x,y)."""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import glob
import numpy as np
import torch

f = sorted(glob.glob(str(_PROJ / "FloorSet" / "LiteTensorData" / "worker_0" / "layouts*.th")))[0]
d = torch.load(f)
tree = d[4][0].numpy().astype(int)
fp = d[5][0].numpy().astype(float)
n = fp.shape[0]
w = fp[:, 0].copy(); h = fp[:, 1].copy()

parent = [-1] * n
left = [-1] * n
right = [-1] * n
children = np.zeros(n, dtype=int)
for p, c, is_r in tree:
    parent[c] = p
    children[p] += 1
    if is_r == 0:
        left[p] = c
    else:
        right[p] = c
root = [i for i in range(n) if parent[i] == -1]
print("root(s):", root, "max children:", children.max())


def pack():
    pos = [None] * n
    # skyline: list of (x_right, y) segments covering [0, inf)
    segs = [(1e18, 0.0)]

    def query(x0, x1):
        best = 0.0
        cur = 0.0
        for xr, y in segs:
            if cur < x1 and xr > x0:
                best = max(best, y)
            cur = xr
            if cur >= x1:
                break
        return best

    def update(x0, x1, y):
        nonlocal segs
        out = []
        cur = 0.0
        for xr, yy in segs:
            a, b = cur, xr
            if b <= x0 or a >= x1:
                out.append((b, yy))
            else:
                if a < x0:
                    out.append((x0, yy))
                if b > x1:
                    out.append((x1, y))
                    out.append((b, yy))
                else:
                    out.append((min(b, x1), y))
            cur = xr
        # merge equal-y neighbours
        merged = []
        for xr, yy in out:
            if merged and merged[-1][1] == yy:
                merged[-1] = (xr, yy)
            else:
                merged.append((xr, yy))
        segs = merged

    def dfs(node, x, y):
        pos[node] = (x, y)
        update(x, x + w[node], y + h[node])
        if left[node] != -1:
            cx = x + w[node]
            dfs(left[node], cx, query(cx, cx + w[left[node]]))
        if right[node] != -1:
            dfs(right[node], x, y + h[node])

    dfs(root[0], 0.0, 0.0)
    return np.array(pos)


got = pack()
ref_xy = fp[:, 2:4]
print("got x range", got[:, 0].min(), got[:, 0].max(), " ref x range", ref_xy[:, 0].min(), ref_xy[:, 0].max())
print("got y range", got[:, 1].min(), got[:, 1].max(), " ref y range", ref_xy[:, 1].min(), ref_xy[:, 1].max())
err = np.abs(got - ref_xy)
print("max abs err per block (x,y):", err.max(0), " mean:", err.mean(0))
print("exact matches:", int((err < 1e-6).all(1).sum()), "/", n)
print("first 5 got/ref:", [(tuple(got[i]), tuple(ref_xy[i])) for i in range(5)])
