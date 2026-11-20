from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys
import numpy as np

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from litetestLoader import FloorplanDatasetLiteTest

ds = FloorplanDatasetLiteTest("../")
rows = []
for idx in range(len(ds)):
    s = ds[idx]
    area, b2b, p2b, pins, cons = s["input"]
    polys, metrics = s["label"]
    n = int((area != -1).sum())
    dims = np.zeros((n, 2))
    xy = np.zeros((n, 2))
    for i in range(n):
        v = polys[i][polys[i][:, 0] != -1]
        xy[i] = (float(v[:, 0].min()), float(v[:, 1].min()))
        dims[i] = (float(v[:, 0].max()) - xy[i][0], float(v[:, 1].max()) - xy[i][1])
    pre = cons[:n, 1].numpy() != 0
    bbox = float(metrics[0])
    tot = float((dims[:, 0] * dims[:, 1]).sum())
    pre_area = float((dims[pre, 0] * dims[pre, 1]).sum()) if pre.any() else 0.0
    if pre.any():
        x0 = xy[pre, 0].min(); y0 = xy[pre, 1].min()
        x1 = (xy[pre, 0] + dims[pre, 0]).max(); y1 = (xy[pre, 1] + dims[pre, 1]).max()
        hull = float((x1 - x0) * (y1 - y0))
    else:
        hull = 0.0
    rows.append(dict(idx=idx, n=n, npre=int(pre.sum()), pre_area=pre_area,
                     hull=hull, hb=hull / bbox, tb=tot / bbox, bbox=bbox))

print(f"{'idx':>3} {'n':>3} {'npre':>4} {'prearea':>8} {'hull':>8} {'hull/bbox':>9} {'tot/bbox':>8}")
for r in rows[::9]:
    print(f"{r['idx']:>3} {r['n']:>3} {r['npre']:>4} {r['pre_area']:>8.0f} {r['hull']:>8.0f} "
          f"{r['hb']:>9.3f} {r['tb']:>8.3f}")
h = np.array([r["hb"] for r in rows]); pa = np.array([r["pre_area"] / r["bbox"] for r in rows])
print("\nhull/bbox : min %.3f med %.3f mean %.3f max %.3f" % (h.min(), np.median(h), h.mean(), h.max()))
print("prearea/bbox: min %.3f med %.3f max %.3f" % (pa.min(), np.median(pa), pa.max()))
print("bbox - tot (waste): med %.0f  mean %.0f" % (
    np.median([r["bbox"] - r["tb"] * r["bbox"] for r in rows]),
    np.mean([r["bbox"] - r["tb"] * r["bbox"] for r in rows])))
