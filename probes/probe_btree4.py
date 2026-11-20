from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import glob
import numpy as np
import torch

files = sorted(glob.glob(str(_PROJ / "FloorSet" / "LiteTensorData" / "worker_0" / "layouts*.th")))
d = torch.load(files[0])


def pack(tree, w, h, n, right_mode="parent"):
    parent = [-1] * n; left = [-1] * n; right = [-1] * n
    for p, c, flag in tree:
        parent[int(c)] = int(p)
        if int(flag) == 0:
            left[int(p)] = int(c)
        else:
            right[int(p)] = int(c)
    root = [i for i in range(n) if parent[i] == -1][0]
    segs = [(0.0, float("inf"), 0.0)]

    def q(x0, x1):
        best = 0.0
        for a, b, y in segs:
            if a < x1 - 1e-12 and b > x0 + 1e-12:
                best = max(best, y)
        return best

    def upd(x0, x1, ynew):
        nonlocal segs
        out = []
        for a, b, y in segs:
            if b <= x0 + 1e-12 or a >= x1 - 1e-12:
                out.append((a, b, y)); continue
            if a < x0 - 1e-12:
                out.append((a, x0, y))
            out.append((max(a, x0), min(b, x1), ynew))
            if b > x1 + 1e-12:
                out.append((x1, b, y))
        out.sort()
        merged = []
        for a, b, y in out:
            if merged and abs(merged[-1][2] - y) < 1e-12 and abs(merged[-1][1] - a) < 1e-12:
                merged[-1] = (merged[-1][0], b, y)
            else:
                merged.append((a, b, y))
        segs = merged

    pos = [None] * n

    def dfs(node, x, y):
        pos[node] = (x, y)
        upd(x, x + w[node], y + h[node])
        if left[node] != -1:
            c = left[node]
            cx = x + w[node]
            dfs(c, cx, q(cx, cx + w[c]))
        if right[node] != -1:
            c = right[node]
            if right_mode == "parent":
                dfs(c, x, y + h[node])
            else:
                dfs(c, x, q(x, x + w[c]))

    dfs(root, 0.0, 0.0)
    return np.array(pos)


for mode in ("parent", "skyline"):
    print("== right_mode:", mode)
    for k in range(4):
        tree = d[4][k].numpy().astype(int)
        fp = d[5][k].numpy().astype(float)
        n = fp.shape[0]
        pos = pack(tree, fp[:, 0].copy(), fp[:, 1].copy(), n, mode)
        err = np.abs(pos - fp[:, 2:4])
        # also compare bbox
        bb = max(pos[:, 0] + fp[:, 0]) * max(pos[:, 1] + fp[:, 1])
        print("  layout %d n=%d maxerr=%.2f exact=%d/%d bbox_new=%.0f bbox_ref=%.0f"
              % (k, n, err.max(), int((err < 1e-6).all(1).sum()), n, bb,
                 float(d[6][k][0])))
