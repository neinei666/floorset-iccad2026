"""Is the GNN's "translation" (features -> sequence pair) actually faithful?

This is the diagnostic the whole Stage-2 verdict rests on, so it measures three
different things and keeps them apart:

1. **Relation level** -- per-pair 4-class agreement with the sequence pair that
   the ground-truth layout induces, split into geometrically-forced pairs
   (side-by-side / stacked) and diagonal pairs (where the class is just a
   topological artefact, so a mismatch there is not an error in any useful
   sense).

2. **Permutation level** -- Kendall tau of the predicted Gamma+ / Gamma- against
   the ground-truth ones.

3. **Layout level** -- decode the predicted sequence pair with the *ground-truth*
   block sizes and compare the resulting coordinates with the ground-truth ones.
   This is the honest test: two different sequence pairs can decode to the same
   layout, and two sequence pairs that look close can decode far apart.

For reference the same harness is also run on deliberately corrupted ground
truth, so the GNN's numbers can be read as "equivalent to corrupting p% of the
relations".

Preplaced blocks are excluded from the feasibility check here (they are pinned in
the layout layer, not here), so the cost column isolates topology+shape error.

Usage:  python work/gnn/probe_translate.py --cases 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import features as F  # noqa: E402
import model as M  # noqa: E402
import spbuild as SB  # noqa: E402

C.bootstrap()

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator, compute_total_score, evaluate_solution,
)
from sp import decode_sp  # noqa: E402

CKPT = C.GNN_DIR / "ckpt" / "gnn.pt"
NOISE = [0.0, 0.03, 0.06, 0.09, 0.12, 0.18, 0.25]


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    net = M.RelationGNN(hidden=cfg.get("hidden", 128), layers=cfg.get("layers", 3))
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


@torch.no_grad()
def predict(net, area, b2b, p2b, pins, cons, n):
    feats = F.case_features(area, b2b, p2b, pins, cons)
    P = n * (n - 1) // 2
    aux = F.pair_aux(feats, *np.triu_indices(n, 1))[:, :2]
    s = dict(n=n, node=feats["node"], edge=feats["edge"].astype(np.int32),
             efeat=feats["efeat"].astype(np.float16), aux=aux.astype(np.float16),
             cls=np.zeros(P, np.int8), wgt=np.ones(P, np.float16),
             kind=np.zeros(P, np.int8),
             clu=feats["clu"].astype(np.int16), mib=feats["mib"].astype(np.int16))
    bt = M.collate([s], "cpu")
    logits = net(bt["node"], bt["edge"], bt["efeat"], bt["pairs"], bt["aux"],
                 bt["clu"], bt["mib"])
    return torch.softmax(logits, -1).numpy()


def corrupt(P, n, p, rng):
    if p <= 0:
        return P
    I, J = np.triu_indices(n, 1)
    flip = rng.random(len(I)) < p
    v = P[I, J].copy()
    v[flip] = 1.0 - v[flip]
    P = P.copy()
    P[I, J] = v
    P[J, I] = 1.0 - v
    return P


def tournaments_from_cls(n, I, J, cls):
    Pp = np.full((n, n), 0.5)
    Pm = np.full((n, n), 0.5)
    pp = np.isin(cls, [C.LEFT, C.BELOW]).astype(float)
    pm = np.isin(cls, [C.LEFT, C.ABOVE]).astype(float)
    Pp[I, J] = pp
    Pp[J, I] = 1 - pp
    Pm[I, J] = pm
    Pm[J, I] = 1 - pm
    np.fill_diagonal(Pp, 0.5)
    np.fill_diagonal(Pm, 0.5)
    return Pp, Pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    ev = ContestEvaluator(str(C.ROOT), verbose=False)
    ev._load_dataset()
    ds = ev.dataset
    net, ck = load_model()
    print(f"model {CKPT.name} epoch {ck.get('epoch')} val {ck.get('val')}")

    cache = []
    for idx in range(min(args.cases, len(ds))):
        inputs, labels = ds[idx]["input"], ds[idx]["label"]
        area_t, b2b, p2b, pins, constraints = inputs
        n = C.block_count(area_t)
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)
        w, h, x, y = C.rects_from_polys(labels[0], n)
        sp = C.sp_from_rects(x, y, w, h)
        if sp is None:
            continue
        gp0, gm0 = sp
        _, _, cls_gt, _, _ = C.pair_orders(gp0, gm0, n)
        cons = torch.as_tensor(np.asarray(constraints)[:n].astype(np.float64)).clone()
        probs = predict(net, area_t, b2b, p2b, pins, cons, n)
        cache.append(dict(idx=idx, n=n, inputs=inputs, baseline=baseline,
                          target_pos=target_pos, w=w, h=h, x=x, y=y, n_=n,
                          gp0=gp0, gm0=gm0, cls_gt=cls_gt, cons=cons,
                          probs=probs, area=np.asarray(area_t[:n], float)))
    print(f"prepared {len(cache)} cases\n")

    def evaluate_sp(c, gp, gm):
        """Decode with ground-truth sizes and score, preplaced excluded."""
        n = c["n"]
        xx, yy = decode_sp(gp, gm, list(c["w"]), list(c["h"]))
        xx = np.asarray(xx); yy = np.asarray(yy)
        pos = [[float(xx[i]), float(yy[i]), float(c["w"][i]), float(c["h"][i])]
               for i in range(n)]
        cons_ev = c["cons"].clone()
        cons_ev[:, 1] = 0
        m = evaluate_solution({"positions": pos, "runtime": 0.02}, c["baseline"],
                              cons_ev, c["inputs"][1], c["inputs"][2], c["inputs"][3],
                              c["inputs"][0], c["target_pos"], median_runtime=0.02)
        dmax = max(np.abs(xx - c["x"]).max(), np.abs(yy - c["y"]).max())
        same = float(np.mean((np.abs(xx - c["x"]) < 1e-6) & (np.abs(yy - c["y"]) < 1e-6)))
        diag = float(np.hypot(c["x"] + c["w"] / 2 - (xx + c["w"] / 2),
                              c["y"] + c["h"] / 2 - (yy + c["h"] / 2)).mean()
                     / np.sqrt(float(c["area"].sum())))
        return m, dmax, same, diag

    # ---------------------------------------------------------------- GNN
    rows = []
    for c in cache:
        n = c["n"]
        I, J = C.triu_pairs(n)
        Pp, Pm = SB.pair_probs_to_tournaments(n, I, J, c["probs"])
        gp_raw = SB.order_from_probs(Pp)
        gm_raw = SB.order_from_probs(Pm)
        gm = SB.boundary_repair(gm_raw, gp_raw, c["cons"].numpy()[:, 4].astype(int))

        _, _, cls_gt, _, _ = C.pair_orders(c["gp0"], c["gm0"], n)
        kind = np.where(
            (c["w"][J] <= c["x"][I]) | (c["w"][I] <= c["x"][J] - c["w"][J]), 0, 0)
        # rebuild the geometric kind of each pair (side-by-side = 2, stacked = 1)
        x1 = c["x"] + c["w"]; y1 = c["y"] + c["h"]
        ox = np.minimum(x1[I], x1[J]) - np.maximum(c["x"][I], c["x"][J])
        oy = np.minimum(y1[I], y1[J]) - np.maximum(c["y"][I], c["y"][J])
        # 'right' means J is left of I
        hsel = (c["x"][J] + c["w"][J] <= c["x"][I] + 1e-9) | (x1[I] <= c["x"][J] + 1e-9)
        vsel = (c["y"][J] + c["h"][J] <= c["y"][I] + 1e-9) | (y1[I] <= c["y"][J] + 1e-9)
        kind = np.where(hsel & (oy > 1e-9), 2, np.where(vsel & (ox > 1e-9), 1, 0))

        for tag, g_plus, g_minus in (("gnn", gp_raw, gm_raw),
                                     ("gnn+bnd", gp_raw, gm)):
            _, _, cls_p, bp, bm = C.pair_orders(g_plus, g_minus, n)
            _, _, _, bp0, bm0 = C.pair_orders(c["gp0"], c["gm0"], n)
            acc = float((cls_p == cls_gt).mean())
            ss = kind > 0
            acc_ss = float((cls_p[ss] == cls_gt[ss]).mean()) if ss.any() else float("nan")
            diag = ~ss
            acc_dg = float((cls_p[diag] == cls_gt[diag]).mean()) if diag.any() else float("nan")
            tau_p = 2 * float((bp == bp0).mean()) - 1
            tau_m = 2 * float((bm == bm0).mean()) - 1
            m, dmax, same, dmean = evaluate_sp(c, g_plus, g_minus)
            rows.append(dict(tag=tag, idx=c["idx"], n=n, acc=acc, acc_ss=acc_ss,
                             acc_dg=acc_dg, tau_p=tau_p, tau_m=tau_m,
                             n_ss=int(ss.sum()), err_ss=int((cls_p[ss] != cls_gt[ss]).sum()),
                             dmax=dmax, same=same, dmean=dmean,
                             cost=m.cost, hpwl=m.hpwl_gap, area=m.area_gap,
                             v=m.violations_relative, feasible=m.is_feasible))

    # -------------------------------------------------------- GT reference
    gt_rows = []
    for c in cache:
        m, dmax, same, dmean = evaluate_sp(c, c["gp0"], c["gm0"])
        gt_rows.append(dict(idx=c["idx"], n=c["n"], cost=m.cost, hpwl=m.hpwl_gap,
                            area=m.area_gap, v=m.violations_relative,
                            acc=1.0, acc_ss=1.0, acc_dg=1.0, tau_p=1.0, tau_m=1.0,
                            same=1.0, dmean=0.0, dmax=0.0))

    print("=" * 78)
    print("%-10s %7s %7s %7s %7s %7s %7s %7s %7s" % (
        "policy", "acc", "acc_ss", "acc_dg", "tau+", "tau-", "same", "dmean", "cost"))
    print("-" * 78)

    def line(tag, rs):
        f = lambda k: np.nanmean([r[k] for r in rs])  # noqa: E731
        print("%-10s %7.4f %7.4f %7.4f %+7.3f %+7.3f %7.3f %7.4f %7.3f" % (
            tag, f("acc"), f("acc_ss"), f("acc_dg"), f("tau_p"), f("tau_m"),
            f("same"), f("dmean"), f("cost")))

    line("gt-sp", gt_rows)
    for tag in ("gnn", "gnn+bnd"):
        line(tag, [r for r in rows if r["tag"] == tag])
    print("-" * 78)
    print("same = fraction of blocks whose decoded (x,y) equals the GT ones exactly")
    print("dmean = mean centre displacement / sqrt(total area)")
    print()
    for tag in ("gnn", "gnn+bnd"):
        rs = [r for r in rows if r["tag"] == tag]
        tot = compute_total_score([r["cost"] for r in rs], [r["n"] for r in rs])
        print(f"{tag:10s} total {tot:.4f}  feasible {sum(r['feasible'] for r in rs)}/{len(rs)}"
              f"  wrong forced relations {sum(r['err_ss'] for r in rs)}"
              f" / {sum(r['n_ss'] for r in rs)}"
              f" ({100*sum(r['err_ss'] for r in rs)/max(1,sum(r['n_ss'] for r in rs)):.2f}%)")

    # ------------------------------------- where does the GNN sit on the noise curve
    print()
    print("equivalence with corrupted ground truth (same harness, GT sizes):")
    print("%8s %8s %8s %8s" % ("p", "acc_ss", "dmean", "cost"))
    for p in NOISE:
        accs, accss, dm, costs, ns = [], [], [], [], []
        for c in cache:
            n = c["n"]
            I, J = C.triu_pairs(n)
            _, _, cls_gt, _, _ = C.pair_orders(c["gp0"], c["gm0"], n)
            Pp, Pm = tournaments_from_cls(n, I, J, cls_gt)
            Pp = corrupt(Pp, n, p, rng)
            Pm = corrupt(Pm, n, p, rng)
            gp = SB.order_from_probs(Pp)
            gm = SB.boundary_repair(SB.order_from_probs(Pm), gp,
                                    c["cons"].numpy()[:, 4].astype(int))
            _, _, cls_p, _, _ = C.pair_orders(gp, gm, n)
            x1 = c["x"] + c["w"]; y1 = c["y"] + c["h"]
            ox = np.minimum(x1[I], x1[J]) - np.maximum(c["x"][I], c["x"][J])
            oy = np.minimum(y1[I], y1[J]) - np.maximum(c["y"][I], c["y"][J])
            hsel = (c["x"][J] + c["w"][J] <= c["x"][I] + 1e-9) | (x1[I] <= c["x"][J] + 1e-9)
            vsel = (c["y"][J] + c["h"][J] <= c["y"][I] + 1e-9) | (y1[I] <= c["y"][J] + 1e-9)
            ss = (hsel & (oy > 1e-9)) | (vsel & (ox > 1e-9))
            accs.append(float((cls_p == cls_gt).mean()))
            accss.append(float((cls_p[ss] == cls_gt[ss]).mean()))
            m, dmax, same, dmean = evaluate_sp(c, gp, gm)
            dm.append(dmean)
            costs.append(m.cost)
            ns.append(n)
        print("%8.3f %8.4f %8.4f %8.3f" % (p, np.mean(accss), np.mean(dm),
                                            compute_total_score(costs, ns)))


if __name__ == "__main__":
    main()
