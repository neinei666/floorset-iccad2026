"""Score all four saved stages using the official evaluator. Optional fresh solve."""

import argparse
import json
import math
import time
import numpy as np

from audit_v9 import cases, ev, evaluate_solution, SHAPELY_AVAILABLE

STAGES = {"v12": "v12", "wire": "v13_fast", "dense": "v13_balanced", "anchor": "v13"}


def metrics(idx, inputs, scoring, pos, runtime):
    n = inputs[0]
    m = evaluate_solution(dict(positions=pos, runtime=1.0), *scoring, median_runtime=1.0)
    if not m.is_feasible:
        raise ValueError((idx, "illegal geometry"))
    cons = np.asarray(inputs[5][:n], dtype=int)
    soft = (cons[:, :2] == 0).all(axis=1)
    xywh = np.asarray(pos, dtype=float)
    xy = xywh[:, :2]
    end = xy + xywh[:, 2:]
    gaps = np.column_stack(
        [
            xy[:, 0] - xy[:, 0].min(),
            end[:, 0].max() - end[:, 0],
            end[:, 1].max() - end[:, 1],
            xy[:, 1] - xy[:, 1].min(),
        ]
    )
    miss = ((gaps >= 1.0e-6) & ((cons[:, 4, None] & [1, 2, 4, 8]) != 0)).any(axis=1)
    assert int(miss.sum()) == m.boundary_violations
    target = np.asarray(inputs[1][:n], dtype=float)[soft]
    maxerr = np.abs(xywh[soft, 2:].prod(axis=1) / target - 1).max(initial=0.0)
    q = 1 + 0.5 * (max(m.hpwl_gap, 0.0) + max(m.area_gap, 0.0))
    return dict(
        idx=idx,
        n=n,
        feasible=True,
        hpwl_gap=m.hpwl_gap,
        area_gap=m.area_gap,
        hpwl=m.hpwl_total,
        hpwl_base=m.hpwl_baseline,
        bbox=m.bbox_area,
        bbox_base=m.bbox_area_baseline,
        v_rel=m.violations_relative,
        n_soft=m.max_possible_violations,
        v_boundary=m.boundary_violations,
        v_grouping=m.grouping_violations,
        v_mib=m.mib_violations,
        overlaps=m.overlap_violations,
        area_viol=m.area_violations,
        dim_viol=m.dimension_violations,
        runtime=runtime,
        cost=m.cost,
        quality=q,
        violation_factor=math.exp(2 * m.violations_relative),
        max_area_error=float(maxerr),
        preplaced_boundary_misses=int(np.sum(miss & (cons[:, 1] != 0))),
    )


def replay(loader, paired, solve=False):
    if not SHAPELY_AVAILABLE:
        raise RuntimeError("Shapely is needed for group checks.")
    if solve:
        model = loader._load_optimizer(str(ev.WORK / "optimizers/v13.py"))

        def observe(key, layout):
            current[STAGES[key]] = dict(positions=layout.tolist(), runtime=time.perf_counter() - start)

        model.observer = observe
    rows = {key: [] for key in STAGES.values()}
    if len(paired) != 100:
        raise ValueError("Expected 100 layouts per stage")
    for idx, inputs, scoring in cases(loader):
        saved = paired[idx]
        assert saved["idx"] == idx and saved["constraints"] == inputs[5][: inputs[0]].int().tolist()
        if solve:
            current = {}
            start = time.perf_counter()
            output = model.solve(*inputs)
            assert current["v13"]["positions"] == output
        for name in rows:
            block = (current if solve else saved)[name]
            row = metrics(idx, inputs, scoring, block["positions"], block["runtime"])
            rows[name].append(row)
        if idx % 20 == 0:
            print(idx, flush=True)
    return rows


def summarize(rows):
    assert len(rows) == 100
    return ev.compute_total_score([r["cost"] for r in rows], [r["n"] for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--solve", action="store_true", help="Run all stages again instead of scoring the saved layouts"
    )
    args = parser.parse_args()
    loader = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    paired = json.loads((ev.VERSIONS / "v13_paired.json").read_text())
    for name, rows in replay(loader, paired, args.solve).items():
        ref = json.loads((ev.VERSIONS / (name + ".json")).read_text())
        for idx, row in enumerate(rows):
            for k in ("cost", "hpwl_gap", "area_gap", "v_rel", "v_boundary", "v_grouping", "v_mib"):
                if not math.isclose(row[k], ref["cases"][idx][k], abs_tol=1.0e-7):
                    raise ValueError((idx, name, k, row[k], ref["cases"][idx][k]))
        total = summarize(rows)
        assert abs(total - ref["total_score"]) < 1.0e-7
        print(name, "total", total, "feasible", len(rows))
