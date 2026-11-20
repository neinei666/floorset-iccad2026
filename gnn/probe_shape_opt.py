"""Shape optimisation for a FIXED sequence pair, with the soft constraints in it.

Why this exists
---------------
`probe_shapes.py` showed that per-block aspect ratios drive the geometry almost
perfectly (hpwl gap 0.002 with the GT sequence pair) but that a boundary-blind
optimum destroys the right/top boundary constraints (V 0.39).  The ground truth
is *not* a slicing structure (0/30 layouts are guillotine-cuttable), so this is
not a floorplan-sizing problem with an exact shape curve -- it has to be
searched.

The search here is a coordinate descent on the log aspect ratio, with

    w_i * h_i = a_i                exact, by construction (band search on r)
    MIB members                    share one r (their areas are always equal)
    locked blocks                  keep their given w, h
    ratio band                     [1/band, band], band = 2 by default: the GT
                                   ratios all live in [0.35, 3] and the band also
                                   acts as a regulariser that protects the
                                   right/top boundary

Objective (everything is cheap, one decode is ~0.06 ms):

    J = bbox/A_est + lam * HPWL/(sum_w*sqrt(A_est))
        + mu  * V_boundary/N_soft + mu * V_cluster/N_soft

`V_cluster` counts cluster groups whose member rectangles do not form one
connected component (that is what the grouping constraint checks), `V_boundary`
counts the four boundary bits exactly like the evaluator does.

Usage
    python work/gnn/probe_shape_opt.py --cases 40 --lam 3 --mu 4
    python work/gnn/probe_shape_opt.py --sweep
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import place as PL  # noqa: E402
import spbuild as SB  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)
from sp import decode_sp  # noqa: E402

BND_L, BND_R, BND_T, BND_B = 1, 2, 4, 8


def boundary_count(X, Y, w, h, bnd):
    """Same four bits the evaluator checks, vectorised."""
    x0, y0 = X.min(), Y.min()
    x1 = (X + w).max()
    y1 = (Y + h).max()
    v = 0
    sel = bnd & BND_L
    if sel.any():
        v += int(((X[sel != 0] - x0).__abs__() > 1e-6).sum())
    sel = bnd & BND_R
    if sel.any():
        v += int((np.abs((X + w)[sel != 0] - x1) > 1e-6).sum())
    sel = bnd & BND_B
    if sel.any():
        v += int((np.abs(Y[sel != 0] - y0) > 1e-6).sum())
    sel = bnd & BND_T
    if sel.any():
        v += int((np.abs((Y + h)[sel != 0] - y1) > 1e-6).sum())
    return v


def cluster_components(X, Y, w, h, members, tol=1e-6):
    """Number of connected components of a cluster's rectangles (touching counts)."""
    k = len(members)
    if k <= 1:
        return 1
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(k):
        i = members[a]
        for b in range(a + 1, k):
            j = members[b]
            ox = min(X[i] + w[i], X[j] + w[j]) - max(X[i], X[j])
            oy = min(Y[i] + h[i], Y[j] + h[j]) - max(Y[i], Y[j])
            if (ox > -tol) and (oy > -tol) and (ox > 1e-9 or oy > 1e-9):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    return len({find(a) for a in range(k)})


def optimize(gp, gm, area, cons, wl, hl, bnet, pnet, wsum, A_est,
             lam=3.0, mu=4.0, band=2.0, sweeps=4, ratios=None):
    n = len(area)
    cons = np.asarray(cons)
    fixed = cons[:, 0] != 0
    pre = cons[:, 1] != 0
    mib = cons[:, 2].astype(int) if cons.shape[1] > 2 else np.zeros(n, int)
    clu = cons[:, 3].astype(int) if cons.shape[1] > 3 else np.zeros(n, int)
    bnd = cons[:, 4].astype(int) if cons.shape[1] > 4 else np.zeros(n, int)
    locked = pre | fixed
    n_soft = max(1, int((bnd != 0).sum()))

    if ratios is None:
        ratios = [r for r in (0.30, 0.38, 0.50, 0.65, 0.80, 1.00, 1.25, 1.55,
                              1.95, 2.45, 3.10) if 1.0 / band - 1e-9 <= r <= band + 1e-9]
        if 1.0 not in ratios:
            ratios.append(1.0)

    base = np.sqrt(np.maximum(area, 1e-9))
    # one free variable per MIB group (their target areas are always equal)
    var_of = list(range(n))
    for g in set(mib.tolist()):
        if g <= 0:
            continue
        mem = [i for i in range(n) if mib[i] == g and not locked[i]]
        for i in mem[1:]:
            var_of[i] = mem[0]
    free_vars = [i for i in range(n) if not locked[i] and var_of[i] == i]
    r = np.ones(n)

    clusters = [[i for i in range(n) if clu[i] == g] for g in sorted(set(clu.tolist()))
                if g > 0]
    clusters = [m for m in clusters if len(m) > 1]

    def shapes(rvec):
        w = base * np.sqrt(rvec)
        h = base / np.sqrt(rvec)
        for i in range(n):
            if locked[i] and wl[i] > 0 and hl[i] > 0:
                w[i], h[i] = float(wl[i]), float(hl[i])
        return w, h

    def score(rvec):
        w, h = shapes(rvec)
        x, y = decode_sp(gp, gm, list(w), list(h))
        X = np.asarray(x); Y = np.asarray(y)
        box = float((X + w).max() * (Y + h).max())
        hp = PL._hpwl(X, Y, w, h, bnet, pnet) / max(wsum, 1e-9)
        J = box / A_est + lam * hp / math.sqrt(A_est)
        if mu > 0:
            vb = boundary_count(X, Y, w, h, bnd)
            vc = sum(max(0, cluster_components(X, Y, w, h, m) - 1) for m in clusters)
            J += mu * (vb + vc) / n_soft
        return J, X, Y, w, h

    J, X, Y, w, h = score(r)
    for _ in range(sweeps):
        improved = False
        for i in free_vars:
            cur = r[i]
            bestJ, bestR = J, cur
            for rr in ratios:
                if abs(rr - cur) < 1e-9:
                    continue
                trial = r.copy()
                for j in range(n):
                    if var_of[j] == i:
                        trial[j] = rr
                J2, _, _, _, _ = score(trial)
                if J2 < bestJ - 1e-12:
                    bestJ, bestR = J2, rr
            if bestR != cur:
                for j in range(n):
                    if var_of[j] == i:
                        r[j] = bestR
                J, X, Y, w, h = score(r)
                improved = True
        if not improved:
            break
    return w, h, X, Y, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--mu", type=float, default=4.0)
    ap.add_argument("--band", type=float, default=2.0)
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    import features as F  # noqa: F401
    import infer as INF
    import model as M

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    ck = torch.load(C.GNN_DIR / "ckpt" / "gnn.pt", map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3))
    net.load_state_dict(ck["state"])
    net.eval()

    cases = []
    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_t, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_t)
        baseline, tp = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        cons = torch.as_tensor(np.asarray(constraints)[:n].astype(np.float64)).clone()
        probs = INF.predict_probs(net, area_t, b2b, p2b, pins, cons)
        I, J = C.triu_pairs(n)
        Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, probs[0])
        gp = SB.order_from_probs(Pp)
        gm = SB.order_from_probs(Pm)
        gmb = SB.boundary_repair(gm, gp, cons.numpy()[:, 4].astype(int))
        cases.append(dict(idx=idx, n=n, inputs=inputs, baseline=baseline, target_pos=tp,
                          cons=cons, sp_gt=C.sp_from_rects(x, y, w, h),
                          sp=(gp, gmb),
                          area=np.asarray(area_t[:n], float),
                          bnet=PL._prep_net(b2b, p2b, pins)[0],
                          pnet=PL._prep_net(b2b, p2b, pins)[1],
                          wsum=max(1e-9, float(np.asarray(b2b)[:, 2].sum()))))
    print(f"prepared {len(cases)} cases")

    def run(c, params):
        consnp = c["cons"].numpy()
        wl = np.array([c["target_pos"][i][2] for i in range(c["n"])])
        hl = np.array([c["target_pos"][i][3] for i in range(c["n"])])
        out = {}
        for name, sp in (("gt", c["sp_gt"]), ("gnn", c["sp"])):
            if sp is None:
                continue
            w, h, X, Y, _ = optimize(sp[0], sp[1], c["area"], consnp, wl, hl,
                                     c["bnet"], c["pnet"], c["wsum"],
                                     float(c["area"].sum()) / 0.96,
                                     band=params["band"], sweeps=params["sweeps"],
                                     lam=params["lam"], mu=params["mu"])
            pos = [[float(X[i]), float(Y[i]), float(w[i]), float(h[i])]
                   for i in range(c["n"])]
            ce = c["cons"].clone(); ce[:, 1] = 0
            m = evaluate_solution({"positions": pos, "runtime": 0.02}, c["baseline"],
                                  ce, c["inputs"][1], c["inputs"][2], c["inputs"][3],
                                  c["inputs"][0], c["target_pos"], median_runtime=0.02)
            out[name] = (m, pos)
        return out

    if args.sweep:
        print(f"{'lam':>5} {'mu':>5} {'band':>5} {'gt-sp':>8} {'gnn-sp':>8}")
        for lam in (1.0, 3.0, 6.0):
            for mu in (0.0, 2.0, 4.0, 8.0):
                for band in (2.0, 3.0):
                    cs, ns = {"gt": [], "gnn": []}, []
                    for c in cases:
                        out = run(c, dict(lam=lam, mu=mu, band=band, sweeps=3))
                        for k, (m, _) in out.items():
                            cs[k].append(m.cost)
                        ns.append(c["n"])
                    print(f"{lam:5.1f} {mu:5.1f} {band:5.1f} "
                          f"{compute_total_score(cs['gt'], ns):8.4f} "
                          f"{compute_total_score(cs['gnn'], ns):8.4f}", flush=True)
        return

    cs, ns = {"gt": [], "gnn": []}, []
    hp, ar, vv = {"gt": [], "gnn": []}, {"gt": [], "gnn": []}, {"gt": [], "gnn": []}
    for c in cases:
        out = run(c, dict(lam=args.lam, mu=args.mu, band=args.band,
                          sweeps=args.sweeps))
        for k, (m, _) in out.items():
            cs[k].append(m.cost); hp[k].append(m.hpwl_gap)
            ar[k].append(m.area_gap); vv[k].append(m.violations_relative)
        ns.append(c["n"])
    print()
    print("%-6s %8s %8s %8s %8s" % ("sp", "cost", "hpwl", "area", "V"))
    for k in ("gt", "gnn"):
        if cs[k]:
            print("%-6s %8.4f %8.3f %8.3f %8.3f" % (
                k, compute_total_score(cs[k], ns), np.mean(hp[k]),
                np.mean(ar[k]), np.mean(vv[k])))
    print("\n(preplaced excluded from feasibility; lam=%.1f mu=%.1f band=%.1f)"
          % (args.lam, args.mu, args.band))


if __name__ == "__main__":
    main()
