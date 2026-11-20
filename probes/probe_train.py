from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys, glob
import numpy as np
import torch

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)


def is_slicing(rects, depth=0):
    if len(rects) <= 1:
        return True
    eps = 1e-9
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    ys = sorted({r[1] for r in rects} | {r[3] for r in rects})
    for x in xs[1:-1]:
        if all(not (r[0] < x - eps and r[2] > x + eps) for r in rects):
            left = [r for r in rects if r[2] <= x + eps]
            right = [r for r in rects if r[0] >= x - eps]
            if left and right and len(left) + len(right) == len(rects):
                return is_slicing(left, depth + 1) and is_slicing(right, depth + 1)
    for y in ys[1:-1]:
        if all(not (r[1] < y - eps and r[3] > y + eps) for r in rects):
            bottom = [r for r in rects if r[3] <= y + eps]
            top = [r for r in rects if r[1] >= y - eps]
            if bottom and top and len(bottom) + len(top) == len(rects):
                return is_slicing(bottom, depth + 1) and is_slicing(top, depth + 1)
    return False


# sanity tests
grid2x2 = [(0, 0, 1, 1), (1, 0, 2, 1), (0, 1, 1, 2), (1, 1, 2, 2)]
print("2x2 grid slicing (expect True):", is_slicing(grid2x2))
pinwheel = [(0, 0, 2, 1), (2, 0, 3, 2), (1, 2, 3, 3), (0, 1, 1, 3)]
print("pinwheel slicing (expect False):", is_slicing(pinwheel))

# training data check
files = sorted(glob.glob(os.path.join(ROOT, "LiteTensorData", "worker_0", "layouts*.th")))
print("\nworker_0 file count:", len(files))
print("first:", os.path.basename(files[0]))
d = torch.load(files[0])
print("top-level len:", len(d))
for i, part in enumerate(d):
    print("  part", i, type(part), len(part) if hasattr(part, "__len__") else "")
print("area[0] shape", tuple(d[0][0].shape))
print("b2b[0] shape", tuple(d[1][0].shape))
print("tree[0] shape", tuple(d[4][0].shape))
print("fp[0] shape", tuple(d[5][0].shape))
print("fp[0][:4]", d[5][0][:4].tolist())
print("metrics[0]", d[6][0].tolist())
print("cons[0][:6]", d[0][0][:6].tolist())
