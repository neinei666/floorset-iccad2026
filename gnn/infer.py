"""End-to-end Stage-2 inference: GNN -> sequence pair -> layout -> score.

Modes
    oracle : take the sequence pair that the ground truth induces (upper bound
             for the placement layer, i.e. "how good would this be with perfect
             relations")
    gnn    : predict the relations with the trained model

Usage:
    python work/gnn/infer.py --mode gnn --ckpt ckpt/gnn.pt --cases 100
    python work/gnn/infer.py --mode oracle --cases 100
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import features as F  # noqa: E402
import labels as L  # noqa: E402
import model as M  # noqa: E402
import place as PL  # noqa: E402
import spbuild as SB  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)


def load_model(path):
    ck = torch.load(C.GNN_DIR / path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3),
                        dropout=cfg.get("dropout", 0.0))
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


@torch.no_grad()
def predict_probs(net, area, b2b, p2b, pins, cons):
    feats = F.case_features(area, b2b, p2b, pins, cons)
    n = feats["n"]
    sample = dict(n=n, node=feats["node"], edge=feats["edge"].astype(np.int32),
                  efeat=feats["efeat"].astype(np.float16),
                  aux=F.pair_aux(feats, *np.triu_indices(n, 1))[:, :2].astype(np.float16),
                  cls=np.zeros(n * (n - 1) // 2, np.int8),
                  wgt=np.ones(n * (n - 1) // 2, np.float16),
                  kind=np.zeros(n * (n - 1) // 2, np.int8),
                  clu=feats["clu"].astype(np.int16), mib=feats["mib"].astype(np.int16))
    bt = M.collate([sample], "cpu")
    logits = net(bt["node"], bt["edge"], bt["efeat"], bt["pairs"], bt["aux"],
                 bt["clu"], bt["mib"])
    return torch.softmax(logits, dim=-1).numpy(), n, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="gnn", choices=["gnn", "oracle"])
    ap.add_argument("--ckpt", default="ckpt/gnn.pt")
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--dens", type=float, default=0.96)
    ap.add_argument("--boundary-repair", type=int, default=1)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--xorder", type=int, default=1)
    ap.add_argument("--place", default="rows", choices=["rows", "decode"])
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    net = None
    if args.mode == "gnn":
        net, ck = load_model(args.ckpt)
        print(f"model {args.ckpt} epoch {ck.get('epoch')} val {ck.get('val')}")

    rows = []
    t0 = time.time()
    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_t, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_t)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        cons = torch.as_tensor(constraints.numpy()[:n]).clone()
        area = np.asarray(area_t[:n], dtype=float)
        consnp = cons.numpy()
        bnd = consnp[:, 4].astype(int)
        pre = consnp[:, 1] != 0
        fix = consnp[:, 0] != 0
        wl = np.zeros(n); hl = np.zeros(n)
        pre_xy = {}
        for i in range(n):
            tw, th = float(target_pos[i][2]), float(target_pos[i][3])
            wl[i], hl[i] = tw, th
            if pre[i]:
                pre_xy[i] = (float(target_pos[i][0]), float(target_pos[i][1]))

        # ---- relations -> sequence pair ----------------------------------
        t1 = time.perf_counter()
        if args.mode == "oracle":
            w, h, x, y = C.rects_from_polys(labels[0], n)
            sp = C.sp_from_rects(x, y, w, h)
            if sp is None:
                rows.append(dict(idx=idx, n=n, cost=10.0, feasible=False, err="cycle"))
                continue
            gp, gm = sp
            gp = SB.boundary_repair(gp, gm, bnd) if False else gp
        else:
            probs, n2, feats = predict_probs(net, area_t, b2b, p2b, pins, cons)
            I, J = np.triu_indices(n, 1)
            Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, probs)
            gp = SB.order_from_probs(Pp)
            gm = SB.order_from_probs(Pm)
        if args.boundary_repair:
            gm = SB.boundary_repair(gm, gp, bnd)

        # ---- layout -------------------------------------------------------
        if args.place == "rows":
            pos = PL.place(gp, gm, area, consnp, wl, hl, pre_xy, dens=args.dens, b2b=b2b, p2b=p2b, pins=pins, lam=args.lam, xorder=args.xorder)
        else:
            ws = np.sqrt(area); hs = ws.copy()
            for i in range(n):
                if fix[i] or pre[i]:
                    ws[i], hs[i] = wl[i], hl[i]
            x0, y0 = SB.decode_sp(gp, gm, list(ws), list(hs))
            anchors = [(i, float(pre_xy[i][0]), float(pre_xy[i][1])) for i in pre_xy]
            s, tx, ty = SB.fit_scale_to_pins(x0, y0, ws, hs, anchors)
            x0, y0, w2, h2 = SB.transform_layout(x0, y0, ws, hs, s, tx, ty,
                                                movable=[not pre[i] for i in range(n)])
            for i in pre_xy:
                x0[i], y0[i] = pre_xy[i]
                w2[i], h2[i] = wl[i], hl[i]
            x0, y0 = SB.resolve_overlaps(x0, y0, w2, h2, [not pre[i] for i in range(n)])
            pos = SB.to_positions(x0, y0, w2, h2)
        rt = time.perf_counter() - t1

        rt_eval = max(rt, 0.02)   # keep RuntimeFactor exactly 1.0
        m = evaluate_solution({"positions": pos, "runtime": rt_eval}, baseline, cons,
                              b2b, p2b, pins, area_t, target_pos,
                              median_runtime=rt_eval)
        rows.append(dict(idx=idx, n=n, cost=m.cost, feasible=bool(m.is_feasible),
                         hpwl_gap=m.hpwl_gap, area_gap=m.area_gap,
                         v_rel=m.violations_relative, v_b=m.boundary_violations,
                         v_g=m.grouping_violations, v_m=m.mib_violations,
                         n_soft=m.max_possible_violations, rt=rt,
                         overlaps=m.overlap_violations, area_v=m.area_violations,
                         dim_v=m.dimension_violations))
        if idx % 20 == 0:
            r = rows[-1]
            print(f"  case {idx:>3} n={n:>3} cost {r['cost']:.3f} feas {r['feasible']} "
                  f"hpwl {r['hpwl_gap']:+.2f} area {r['area_gap']:+.2f} "
                  f"V {r['v_rel']:.2f} ({r['rt']*1e3:.0f} ms)", flush=True)

    ok = [r for r in rows if "cost" in r]
    costs = [r["cost"] for r in ok]
    ns = [r["n"] for r in ok]
    total = compute_total_score(costs, ns)
    print()
    print(f"[{args.mode}] total {total:.4f}  feasible {sum(r['feasible'] for r in ok)}/{len(ok)}  "
          f"elapsed {time.time()-t0:.0f}s")
    for k in ("hpwl_gap", "area_gap", "v_rel"):
        v = [r[k] for r in ok]
        print(f"  {k:9s} mean {np.mean(v):+.3f}  median {np.median(v):+.3f}")
    print(f"  violations boundary {sum(r['v_b'] for r in ok)}  "
          f"grouping {sum(r['v_g'] for r in ok)}  mib {sum(r['v_m'] for r in ok)}  "
          f"/ {sum(r['n_soft'] for r in ok)} soft")
    if args.save:
        import json
        (C.GNN_DIR / args.save).write_text(json.dumps(
            dict(mode=args.mode, total=total, cases=rows), indent=1))
        print(f"  saved {args.save}")


if __name__ == "__main__":
    main()
