from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os, sys, time
import torch

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
os.chdir(os.path.join(ROOT, "iccad2026contest"))

from litetestLoader import FloorplanDatasetLiteTest

t0 = time.time()
ds = FloorplanDatasetLiteTest("../")
print("len(dataset) =", len(ds), "files =", len(ds.all_input_files))
print("first files:", [os.path.relpath(p, ROOT) for p in ds.all_input_files[:3]])
print("load ds in %.2fs" % (time.time() - t0))

for idx in [0, 1, 5, 9, 50, 99]:
    s = ds[idx]
    area, b2b, p2b, pins, cons = s["input"]
    polys, metrics = s["label"]
    n = int((area != -1).sum())
    print("\n=== idx", idx, "n_blocks", n)
    print("shapes:", tuple(area.shape), tuple(b2b.shape), tuple(p2b.shape),
          tuple(pins.shape), tuple(cons.shape), tuple(polys.shape), tuple(metrics.shape))
    print("area min/max/sum: %.3f %.3f %.3f" % (float(area[:n].min()), float(area[:n].max()), float(area[:n].sum())))
    print("constraint nonzero per col [fixed,preplaced,mib,cluster,boundary]:",
          [int((cons[:n, c] != 0).sum()) for c in range(cons.shape[1])])
    print("b2b edges:", int((b2b[:, 0] != -1).sum()), " p2b edges:", int((p2b[:, 0] != -1).sum()),
          " pins:", int((pins[:, 0] != -1).sum()))
    print("metrics [area,pins,nets,b2b,p2b,hard,b2b_wl,p2b_wl]:", [round(float(x), 3) for x in metrics])
    xs0, ys0, xs1, ys1 = [], [], [], []
    for i in range(n):
        p = polys[i]
        v = p[p[:, 0] != -1]
        xs0.append(float(v[:, 0].min())); ys0.append(float(v[:, 1].min()))
        xs1.append(float(v[:, 0].max())); ys1.append(float(v[:, 1].max()))
    x0, y0, x1, y1 = min(xs0), min(ys0), max(xs1), max(ys1)
    bb = (x1 - x0) * (y1 - y0)
    print("GT bbox: x[%.3f,%.3f] y[%.3f,%.3f] area=%.3f  sum_block_area/bbox=%.4f"
          % (x0, x1, y0, y1, bb, float(area[:n].sum()) / bb))
    pv = pins[pins[:, 0] != -1]
    if len(pv):
        print("pins x[%.3f,%.3f] y[%.3f,%.3f]  (bbox x[%.3f,%.3f] y[%.3f,%.3f])"
              % (float(pv[:, 0].min()), float(pv[:, 0].max()), float(pv[:, 1].min()), float(pv[:, 1].max()),
                 x0, x1, y0, y1))
    w = b2b[b2b[:, 0] != -1][:, 2]
    print("b2b weight min/max/sum: %.3f %.3f %.1f" % (float(w.min()), float(w.max()), float(w.sum())))
    w2 = p2b[p2b[:, 0] != -1][:, 2]
    if len(w2):
        print("p2b weight min/max/sum: %.3f %.3f %.1f" % (float(w2.min()), float(w2.max()), float(w2.sum())))
