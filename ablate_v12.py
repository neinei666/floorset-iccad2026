"""Offline ablation on cached v11 coordinates. Run after verify_v12.py."""

from pathlib import Path
import json
import math
import sys
from unittest.mock import patch

import numpy as np
from audit_v9 import cases, ev, evaluate_solution, SHAPELY_AVAILABLE
from iccad2026_evaluate import compute_total_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "optimizers"))
import v12


def main():
    if not SHAPELY_AVAILABLE:
        raise RuntimeError("Shapely is required for grouping checks.")
    loader = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    solver = v12.Portfolio()
    paired = json.loads((ev.VERSIONS / "v12_paired.json").read_text())
    records = {name: [] for name in ["v11", "refit_only", "search_only", "v12"]}
    max_area_error = dict.fromkeys(["v11", "v12_fast", "v12"], 0.0)
    for idx, inputs, scoring in cases(loader):
        n, area, _, _, _, constraints, _ = inputs
        soft = (np.asarray(constraints[:n, :2]) == 0).all(axis=1)
        for name in max_area_error:
            sizes = np.array(paired[idx][name]["positions"])[soft, 2:]
            targets = np.array(area[:n].tolist())[soft]
            error = np.abs(sizes.prod(axis=1) / targets - 1).max(initial=0.0)
            max_area_error[name] = max(max_area_error[name], float(error))
        start = paired[idx]["v11"]["positions"]
        layouts = {"v11": start, "v12": paired[idx]["v12"]["positions"]}
        with patch.object(v12.v11.RefinedRows, "solve", return_value=start):
            with patch.object(v12, "refine", lambda initial, *args: initial):
                layouts["search_only"] = solver.solve(*inputs)
        # No change to the initial layout or the order of its blocks.
        net = v12.net_arrays(*(v12._as_matrix(a, w) for a, w in zip(inputs[2:5], (3, 3, 2))), n)
        layouts["refit_only"] = v12.refine(
            np.asarray(start),
            np.asarray(constraints[:n], int),
            np.asarray(area[:n], float),
            net,
            3,
            3.0,
        ).tolist()
        for name, pos in layouts.items():
            m = evaluate_solution(dict(positions=pos, runtime=1.0), *scoring, median_runtime=1.0)
            if not m.is_feasible:
                raise ValueError((name, idx))
            records[name].append(
                dict(
                    idx=idx,
                    n=n,
                    cost=m.cost,
                    v_rel=m.violations_relative,
                    v_boundary=m.boundary_violations,
                    v_grouping=m.grouping_violations,
                    v_mib=m.mib_violations,
                    hpwl_gap=m.hpwl_gap,
                    area_gap=m.area_gap,
                )
            )
        if idx % 20 == 0:
            print(idx, flush=True)
    if len(records["v11"]) != 100:
        raise ValueError("Expected 100 cases")
    summary = {}
    for name, rows in records.items():
        ns = [r["n"] for r in rows]
        result = dict(total_score=compute_total_score([r["cost"] for r in rows], ns))
        for k in ("v_rel", "hpwl_gap", "area_gap"):
            result[k] = float(np.average([r[k] for r in rows], weights=np.exp(np.array(ns) / 12)))
        for k in ("v_boundary", "v_grouping", "v_mib"):
            result[k] = int(sum(r[k] for r in rows))
        if name in ("v11", "v12"):
            ref = json.loads((ev.VERSIONS / (name + ".json")).read_text())
            assert math.isclose(result["total_score"], ref["total_score"], abs_tol=1.0e-7)
        summary[name] = result
        print(name, result)
    print(max_area_error)
    (ev.VERSIONS / "v12_ablation.json").write_text(
        json.dumps(dict(summary=summary, max_area_error=max_area_error, cases=records), indent=2)
    )


if __name__ == "__main__":
    main()
