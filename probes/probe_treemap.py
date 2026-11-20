"""Compare two legalisers on top of the same analytic placement:
  (a) rows  (current v3)
  (b) kd-tree treemap driven by the analytic coordinates
Both are zero-waste for soft blocks.
"""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys, os, math
import torch
ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))
from iccad2026_evaluate import ContestEvaluator, evaluate_solution, calculate_hpwl_b2b, calculate_hpwl_p2b, calculate_bbox_area
import importlib.util
spec = importlib.util.spec_from_file_location("v3", str(_PROJ / "work" / "optimizers" / "v3_analytic.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def treemap(blocks, area, cx, cy, x0, y0, W, H, fixed, wfix, hfix):
    """Recursive kd-tree: cut the longer side of the cell, split blocks by the
    analytic order along that axis, split the area proportionally."""
    out = {}
    stack = [(blocks, x0, y0, W, H)]
    while stack:
        blks, X, Y, w, h = stack.pop()
        if len(blks) == 1:
            i = blks[0]
            if fixed[i]:
                out[i] = (X, Y, wfix[i], hfix[i])
            else:
                out[i] = (X, Y, w, h)
            continue
        total = sum(area[i] for i in blks)
        half = total / 2
        if w >= h:
            order = sorted(blks, key=lambda i: cx[i])
        else:
            order = sorted(blks, key=lambda i: cy[i])
        acc, cut, best = 0.0, 1, None
        for k in range(1, len(order)):
            acc += area[order[k - 1]]
            d = abs(acc - half)
            if best is None or d < best:
                best, cut = d, k
        left, right = order[:cut], order[cut:]
        la = sum(area[i] for i in left)
        frac = la / total
        if w >= h:
            stack.append((left, X, Y, w * frac, h))
            stack.append((right, X + w * frac, Y, w * (1 - frac), h))
        else:
            stack.append((left, X, Y, w, h * frac))
            stack.append((right, X, Y + h * frac, w, h * (1 - frac)))
    return out


opt = mod.AnalyticOptimizer()
ev = ContestEvaluator(ROOT, verbose=False); ev._load_dataset()
for idx in (0, 5, 50, 80):
    sample = ev.dataset[idx]
    inputs, labels = sample["input"], sample["label"]
    area, b2b, p2b, pins, cons = inputs
    n = int((area != -1).sum())
    baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    tgt = torch.full((n, 4), -1.0)
    for i in range(n):
        if cons[i, 1] != 0: tgt[i] = torch.tensor([float(v) for v in target_pos[i]])
        elif cons[i, 0] != 0:
            tgt[i, 2] = float(target_pos[i][2]); tgt[i, 3] = float(target_pos[i][3])

    a = [max(1e-6, float(area[i])) for i in range(n)]
    c_fixed = cons[:, 0].cpu().numpy() != 0
    c_pre = cons[:, 1].cpu().numpy() != 0
    wf = [math.sqrt(a[i]) if not c_fixed[i] else float(tgt[i][2]) for i in range(n)]
    hf = [math.sqrt(a[i]) if not c_fixed[i] else float(tgt[i][3]) for i in range(n)]
    cx, cy = opt._quadratic(n, a, wf, hf, b2b, p2b, pins,
                            [float(tgt[i][0]) for i in range(n)],
                            [float(tgt[i][1]) for i in range(n)], c_pre)
    free = [i for i in range(n) if not c_pre[i]]
    total = sum(a[i] for i in free)
    fxs = [cx[i] for i in free]; fys = [cy[i] for i in free]
    aw = max(1e-6, max(fxs) - min(fxs)); ah = max(1e-6, max(fys) - min(fys))
    aspect = max(0.3, min(3.0, aw / ah))
    W = math.sqrt(total * aspect); H = total / W

    pre = [i for i in range(n) if c_pre[i]]
    hx1 = max([float(tgt[i][0]) + wf[i] for i in pre] or [0.0])
    hy0 = min([float(tgt[i][1]) for i in pre] or [0.0])
    pos = treemap(free, a, cx, cy, hx1, hy0, W, H, c_fixed, wf, hf)
    P = [(0, 0, 0, 0)] * n
    for i in range(n):
        if c_pre[i]:
            P[i] = (float(tgt[i][0]), float(tgt[i][1]), wf[i], hf[i])
        else:
            x, y, w, h = pos[i]
            P[i] = (x, y, w, h)
    # fixed blocks may leave gaps: measure actual bbox & violations
    m = evaluate_solution({"positions": P, "runtime": 1.0}, baseline, cons, b2b, p2b, pins, area, target_pos, median_runtime=1.0)
    print(f"case {idx} n={n} feas={m.is_feasible} ov={m.overlap_violations} "
          f"hpwl {m.hpwl_gap:+.3f} area {m.area_gap:+.3f} cost {m.cost:.3f}")
