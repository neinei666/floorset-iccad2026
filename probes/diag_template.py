from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import os
import sys

import torch

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))

# 1) training loader
from liteLoader import FloorplanDatasetLite

ds = FloorplanDatasetLite("../")
print("training samples:", len(ds))
s = ds[0]
print("  input shapes:", [tuple(t.shape) for t in s["input"]])
print("  label shapes:", [tuple(t.shape) for t in s["label"]])

# 2) why is the official template infeasible?
from iccad2026_evaluate import ContestEvaluator, evaluate_solution

ev = ContestEvaluator(ROOT, verbose=False)
ev._load_dataset()
opt = ev._load_optimizer(os.path.join(ROOT, "iccad2026contest", "optimizer_template.py"))

for idx in (0, 5):
    sample = ev.dataset[idx]
    inputs, labels = sample["input"], sample["label"]
    area, b2b, p2b, pins, cons = inputs
    n = int((area != -1).sum())
    baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    tgt = torch.full((n, 4), -1.0)
    for i in range(n):
        if cons[i, 1] != 0:
            tgt[i] = torch.tensor([float(v) for v in target_pos[i]])
        elif cons[i, 0] != 0:
            tgt[i, 2] = float(target_pos[i][2])
            tgt[i, 3] = float(target_pos[i][3])
    pos = opt.solve(n, area, b2b, p2b, pins, cons, tgt)
    m = evaluate_solution({"positions": pos, "runtime": 1.0}, baseline, cons,
                          b2b, p2b, pins, area, target_pos, median_runtime=1.0)
    print(f"\ncase {idx}: n={n} feasible={m.is_feasible}")
    print(f"  overlaps={m.overlap_violations}  area_violations={m.area_violations}  "
          f"dimension_violations={m.dimension_violations}")
    print(f"  hpwl_gap={m.hpwl_gap:+.3f}  area_gap={m.area_gap:+.3f}")
    print(f"  V_rel={m.violations_relative:.3f}  (boundary={m.boundary_violations}, "
          f"grouping={m.grouping_violations}, mib={m.mib_violations}, n_soft={m.max_possible_violations})")
    print(f"  fixed blocks={int((cons[:n, 0] != 0).sum())}, "
          f"preplaced={int((cons[:n, 1] != 0).sum())}")
