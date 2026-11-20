"""Why does run_eval (v8_gnn) score differently from gnn/infer.py on the same ckpt?"""
import sys

sys.path.insert(0, r"D:\eda_project\work\gnn")
sys.path.insert(0, r"D:\eda_project\work\optimizers")
import numpy as np
import torch
import common as C

C.bootstrap()
from iccad2026_evaluate import ContestEvaluator, evaluate_solution
import v8_gnn

ev = ContestEvaluator(str(C.ROOT), verbose=False)
ev._load_dataset()
ds = ev.dataset
opt = v8_gnn.GNNOptimizer()

import features as F
import model as M
import place as PL
import spbuild as SB

for idx in (0, 20, 40):
    inputs, labels = ds[idx]["input"], ds[idx]["label"]
    area_t, b2b, p2b, pins, constraints = inputs
    n = C.block_count(area_t)
    baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
    cons = np.array(constraints)[:n]
    area = np.asarray(area_t[:n], float)

    # --- path A: exactly what infer.py does --------------------------------
    probs = v8_gnn.predict_pair_probs(opt.net, area_t, b2b, p2b, pins,
                                      torch.as_tensor(cons))
    I, J = np.triu_indices(n, 1)
    Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, probs)
    gp = SB.order_from_probs(Pp)
    gm = SB.boundary_repair(SB.order_from_probs(Pm), gp, cons[:, 4].astype(int))
    wl = np.array([tp[i][2] for i in range(n)])
    hl = np.array([tp[i][3] for i in range(n)])
    pre = cons[:, 1] != 0
    pre_xy = {i: (tp[i][0], tp[i][1]) for i in range(n) if pre[i]}
    posA = PL.place(gp, gm, area, cons, wl, hl, pre_xy,
                    b2b=b2b, p2b=p2b, pins=pins)

    # --- path B: the optimizer wrapper -----------------------------------
    tgt = torch.full((n, 4), -1.0)
    for i in range(n):
        if constraints[i, 1] != 0:
            tgt[i] = torch.tensor([float(v) for v in tp[i]])
        elif constraints[i, 0] != 0:
            tgt[i, 2] = float(tp[i][2])
            tgt[i, 3] = float(tp[i][3])
    posB = opt.solve(n, area_t, b2b, p2b, pins, constraints, tgt)

    mA = evaluate_solution({"positions": posA, "runtime": 1e-6}, baseline, torch.as_tensor(cons),
                           b2b, p2b, pins, area_t, tp, median_runtime=1e-6)
    mB = evaluate_solution({"positions": posB, "runtime": 1e-6}, baseline, torch.as_tensor(cons),
                           b2b, p2b, pins, area_t, tp, median_runtime=1e-6)
    d = max(max(abs(a[k] - b[k]) for k in range(4)) for a, b in zip(posA, posB))
    print("case %3d  A cost %.4f (hpwl %+.3f area %+.3f V %.3f)  B cost %.4f  max|dpos| %.6f" % (idx, mA.cost, mA.hpwl_gap, mA.area_gap, mA.violations_relative, mB.cost, d))
