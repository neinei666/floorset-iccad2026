"""Sweep the only knob of v3 (rows_per_side) over the 100 validation cases."""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import sys
import os
import math

import torch

ROOT = str(_PROJ / "FloorSet")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "iccad2026contest"))
os.chdir(os.path.join(ROOT, "iccad2026contest"))

from iccad2026_evaluate import (ContestEvaluator, evaluate_solution,
                                compute_total_score)
import importlib.util

spec = importlib.util.spec_from_file_location(
    "v3", str(_PROJ / "work" / "optimizers" / "v3_analytic.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

ev = ContestEvaluator(ROOT, verbose=False)
ev._load_dataset()

data = []
for idx in range(len(ev.dataset)):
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
    data.append((idx, n, area, b2b, p2b, pins, cons, baseline, target_pos, tgt))

for rps in (0.7, 0.85, 1.0, 1.2, 1.45):
    opt = mod.AnalyticOptimizer(rows_per_side=rps)
    costs = []
    for (idx, n, area, b2b, p2b, pins, cons, baseline, target_pos, tgt) in data:
        pos = opt.solve(n, area, b2b, p2b, pins, cons, tgt)
        m = evaluate_solution({"positions": pos, "runtime": 1.0}, baseline, cons,
                              b2b, p2b, pins, area, target_pos, median_runtime=1.0)
        costs.append(m.cost)
    total = compute_total_score(costs, [d[1] for d in data])
    print(f"rows_per_side={rps:<5} total={total:.4f}  mean_cost={sum(costs)/len(costs):.3f}")
