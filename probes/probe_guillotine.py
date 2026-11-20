from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys
import numpy as np
import torch

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")


def rects_of(sample):
    area, b2b, p2b, pins, cons = sample["input"]
    polys, metrics = sample["label"]
    n = int((area != -1).sum())
    out = []
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        x0, y0 = float(v[:, 0].min()), float(v[:, 1].min())
        x1, y1 = float(v[:, 0].max()), float(v[:, 1].max())
        out.append((x0, y0, x1, y1))
    return out


def is_slicing(rects, depth=0, limit=200):
    """Recursively test guillotine-cuttable."""
    if len(rects) <= 1:
        return True
    if depth > limit:
        return False
    eps = 1e-6
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    ys = sorted({r[1] for r in rects} | {r[3] for r in rects})
    # candidate vertical cuts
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


ok = 0
res = []
for idx in range(len(ds)):
    r = rects_of(ds[idx])
    v = is_slicing(r)
    res.append((idx, len(r), v))
    ok += v
print("slicing layouts: %d / %d" % (ok, len(res)))
print("non-slicing idxs:", [i for i, n, v in res if not v][:20])

# training sample structure
from liteLoader import FloorplanDatasetLite
tr = FloorplanDatasetLite("../")
print("train len:", len(tr))
s = tr[0]
for k, v in zip(["area", "b2b", "p2b", "pins", "cons"], s["input"]):
    print(k, tuple(v.shape), v.dtype)
for k, v in zip(["tree", "fp", "metrics"], s["label"]):
    print(k, tuple(v.shape), v.dtype)
print("fp sample:", s["label"][1][:5].tolist())
print("tree sample:", s["label"][0][:5].tolist())
print("metrics:", s["label"][2].tolist())
