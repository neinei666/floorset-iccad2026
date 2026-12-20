"""Recheck saved v14 geometries with official costs, or recompute using --solve.

The hypothetical timing table uses a common relative runtime for all cases.
Only the neutral column is comparable to run_eval.py and prior public results.
"""

import argparse
import json
import math
import statistics
import time
import numpy as np

from audit_v9 import cases, ev, SHAPELY_AVAILABLE
from verify_v13 import metrics, summarize
from iccad2026_evaluate import compute_cost, compute_total_score

KEYS = ("v12", "v13", "swapped", "v14", "v14_sprint")


def locked_edges(inputs):
    """Only count contradictions forced by the preplaced input rectangles."""
    n, _, _, _, _, constraint, requested = inputs
    c = np.asarray(constraint[:n], int)
    ids = np.flatnonzero(c[:, 1] != 0)
    if not len(ids):
        return []
    pos = np.asarray(requested[:n], float)[ids]
    x, y, w, h = pos.T
    # A different pinned block can force the bounding box beyond a required
    # side. Allow for 1e-4 position and dimension tolerances on both blocks.
    bound = np.column_stack((-x, x + w, y + h, -y))
    contradictions = []
    for k, i in enumerate(ids):
        for side, bit in enumerate((1, 2, 4, 8)):
            j = bound[:, side].argmax()
            if c[i, 4] & bit and bound[j, side] - bound[k, side] > 4.01e-4:
                sign = -1 if side in (0, 3) else 1
                contradictions.append(
                    dict(
                        block=int(i),
                        other=int(ids[j]),
                        edge=("left", "right", "top", "bottom")[side],
                        required=float(sign * bound[k, side]),
                        forced=float(sign * bound[j, side]),
                    )
                )
                break
    return contradictions


def hypothetical(rows, ratio):
    return compute_total_score(
        [compute_cost(r["hpwl_gap"], r["area_gap"], r["v_rel"], ratio, r["feasible"]) for r in rows],
        [r["n"] for r in rows],
    )


def analyze(paired, solve=False):
    if not SHAPELY_AVAILABLE:
        raise RuntimeError("Please install Shapely.")
    loader = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    if solve:
        full = loader._load_optimizer(str(ev.WORK / "optimizers/v14.py"))
        sprint = loader._load_optimizer(str(ev.WORK / "optimizers/v14_sprint.py"))

        def observe(key, layout):
            if key in ("v12", "v13", "swapped"):
                current[key] = dict(positions=layout.tolist(), runtime=time.perf_counter() - start)

        full.observer = observe
    rows = {k: [] for k in KEYS}
    conflicts = {}
    if len(paired) != 100:
        raise ValueError("Expected 100 cases")
    for idx, inputs, scoring in cases(loader):
        saved = paired[idx]
        if saved["idx"] != idx or saved["constraints"] != inputs[5][: inputs[0]].int().tolist():
            raise ValueError(("Input mismatch", idx))
        if solve:
            current = {}
            for k, model in [("v14", full), ("v14_sprint", sprint)]:
                start = time.perf_counter()
                pos = model.solve(*inputs)
                current[k] = dict(positions=pos, runtime=time.perf_counter() - start)
        else:
            current = saved
        for k in KEYS:
            r = current[k]
            rows[k].append(metrics(idx, inputs, scoring, r["positions"], r["runtime"]))
        conflict = locked_edges(inputs)
        if conflict:
            conflicts[idx] = conflict
        if idx % 20 == 0:
            print(idx, flush=True)
    return rows, conflicts


def report(rows, conflicts):
    ns = [r["n"] for r in rows["v13"]]
    weights = np.exp(np.array(ns) / 12)
    floor = compute_total_score(
        [
            math.exp(2 * len(conflicts.get(i, [])) / max(1, r["n_soft"]))
            for i, r in enumerate(rows["v13"])
        ],
        ns,
    )
    result = dict(neutral_lower_bound=floor, preplaced_conflicts=conflicts, stages={})
    for key, rr in rows.items():
        total = summarize(rr)
        times = [r["runtime"] for r in rr]
        delta = np.array([r["cost"] - b["cost"] for r, b in zip(rr, rows["v13"])])
        a = dict(
            neutral_score=total,
            feasible=sum(r["feasible"] for r in rr),
            mean_s=statistics.mean(times),
            median_s=statistics.median(times),
            max_s=max(times),
            max_area_error=max(r["max_area_error"] for r in rr),
            zero_soft=sum(r["v_rel"] == 0 for r in rr),
            perfect=sum(r["cost"] == 1 for r in rr),
            better=int(sum(delta < -1.0e-7)),
            tied=int(sum(abs(delta) <= 1.0e-7)),
            worse=int(sum(delta > 1.0e-7)),
            regressions=np.flatnonzero(delta > 1.0e-7).tolist(),
            best_gain_idx=int(delta.argmin()),
            worst_change_idx=int(delta.argmax()),
        )
        for k in ("hpwl_gap", "area_gap", "v_rel"):
            a[k] = float(np.average([r[k] for r in rr], weights=weights))
        for k in ("v_boundary", "v_grouping", "v_mib", "preplaced_boundary_misses"):
            a[k] = sum(r[k] for r in rr)
        a["hypothetical_only"] = {
            str(ratio): hypothetical(rr, ratio)
            for ratio in (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.2)
        }
        # Below the upper score cap and above the time bonus floor.
        a["ratio_for_0.95"] = (0.95 / total) ** (1 / 0.3)
        a["ratio_for_1.00"] = (1 / total) ** (1 / 0.3)
        assert abs(hypothetical(rr, a["ratio_for_0.95"]) - 0.95) < 1.0e-7
        result["stages"][key] = a
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", action="store_true", help="Also rebuild placements from scratch.")
    args = ap.parse_args()
    saved = json.loads((ev.VERSIONS / "v14_paired.json").read_text())
    rows, conflicts = analyze(saved, args.solve)
    summary = report(rows, conflicts)
    for name in KEYS:
        scores = summary["stages"][name]
        if name != "swapped":
            ref = json.loads((ev.VERSIONS / (name + ".json")).read_text())
            for idx, row in enumerate(rows[name]):
                for k in ("cost", "hpwl_gap", "area_gap", "v_rel", "v_boundary", "v_grouping", "v_mib"):
                    if not math.isclose(row[k], ref["cases"][idx][k], abs_tol=1e-7):
                        raise ValueError((idx, name, k, row[k], ref["cases"][idx][k]))
            if abs(scores["neutral_score"] - ref["total_score"]) > 1e-7:
                raise ValueError(name)
        print(name, scores["neutral_score"], scores["feasible"])
    print("Pinned edge conflicts", sorted(conflicts), "lower bound", summary["neutral_lower_bound"])
