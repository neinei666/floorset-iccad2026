"""Re-run all three solvers, rotating execution order, and verify saved results."""

import json
import math
import statistics
import time
from audit_v9 import cases, ev, evaluate_solution, SHAPELY_AVAILABLE

SOLVERS = {"v11": "v11.py", "v12_fast": "v12_fast.py", "v12": "v12.py"}


def main():
    if not SHAPELY_AVAILABLE:
        raise RuntimeError("Install Shapely before validating grouping.")
    loader = ev.ContestEvaluator(str(ev.ROOT), verbose=False)
    models = {
        k: loader._load_optimizer(str(ev.WORK / "optimizers" / file)) for k, file in SOLVERS.items()
    }
    records = {k: json.loads((ev.VERSIONS / (k + ".json")).read_text())["cases"] for k in models}
    rows = []
    names = list(models)
    for idx, inputs, scoring in cases(loader):
        res = dict(idx=idx, constraints=inputs[5][: inputs[0]].int().tolist())
        shift = idx % len(names)
        for key in names[shift:] + names[:shift]:
            start = time.perf_counter()
            pos = models[key].solve(*inputs)
            rt = time.perf_counter() - start
            m = evaluate_solution(dict(positions=pos, runtime=1.0), *scoring, median_runtime=1.0)
            ref = records[key][idx]
            if (
                not m.is_feasible
                or not math.isclose(m.cost, ref["cost"], abs_tol=1e-7)
                or (m.boundary_violations, m.grouping_violations, m.mib_violations)
                != (ref["v_boundary"], ref["v_grouping"], ref["v_mib"])
            ):
                raise ValueError((idx, key, m.cost, ref["cost"]))
            res[key] = dict(positions=pos, runtime=rt)
        rows.append(res)
        if idx % 20 == 0:
            print(idx, flush=True)
    if len(rows) != 100:
        raise ValueError("Expected 100 cases")
    for key in models:
        times = [r[key]["runtime"] * 1000 for r in rows]
        print(key, "mean and median solve time in ms", statistics.mean(times), statistics.median(times))
    (ev.VERSIONS / "v12_paired.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
