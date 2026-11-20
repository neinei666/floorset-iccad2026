"""Run an optimizer on the 100 validation cases and record a full-metric version.

Unlike `iccad2026_evaluate.py --evaluate`, this keeps the *decomposition* of the
cost (hpwl gap, area gap, each soft-violation type, runtime) so the dashboard can
show which factor is hurting.

Usage:
    python run_eval.py --optimizer optimizers/v1_rowtiling.py --id v1 --name "row tiling"
    python run_eval.py --from-json <results.json> --id v0 --name "official template"
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent / "FloorSet"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "iccad2026contest"))

from iccad2026_evaluate import (  # noqa: E402
    ContestEvaluator,
    evaluate_solution,
    compute_total_score,
)

VERSIONS = WORK / "versions"


def git_hash():
    try:
        out = subprocess.run(["git", "-C", str(WORK), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def run_optimizer(optimizer_path: Path, data_path: Path):
    ev = ContestEvaluator(str(data_path), verbose=False)
    ev._load_dataset()
    opt = ev._load_optimizer(str(optimizer_path))
    cases = []
    for idx in range(len(ev.dataset)):
        sample = ev.dataset[idx]
        inputs, labels = sample["input"], sample["label"]
        area_target, b2b, p2b, pins, constraints = inputs
        n = int((area_target != -1).sum())
        baseline, target_pos = ev._extract_baseline(idx, labels, b2b, p2b, pins, n)

        tgt = torch.full((n, 4), -1.0)
        nc = constraints.shape[1] if constraints.dim() > 1 else 0
        for i in range(n):
            if nc > 1 and constraints[i, 1] != 0:
                tgt[i] = torch.tensor([float(v) for v in target_pos[i]])
            elif nc > 0 and constraints[i, 0] != 0:
                tgt[i, 2] = float(target_pos[i][2])
                tgt[i, 3] = float(target_pos[i][3])

        t0 = time.perf_counter()
        try:
            positions = opt.solve(n, area_target, b2b, p2b, pins, constraints, tgt)
        except Exception as e:  # noqa: BLE001
            cases.append(dict(idx=idx, n=n, feasible=False, error=str(e), cost=10.0,
                              hpwl_gap=0.0, area_gap=0.0, v_rel=1.0, runtime=0.0))
            continue
        rt = time.perf_counter() - t0

        # Local scoring must use RuntimeFactor == 1.0.  evaluate_solution
        # computes  runtime_factor = runtime / max(median_runtime, 0.01)  and
        # then  max(0.7, runtime_factor ** 0.3).  The 0.01 floor means that
        # passing a sub-10 ms runtime silently turns the factor into rt/0.01,
        # i.e. a bonus, so the reported score would depend on how the timer
        # happened to run.  Passing identical values >= 0.01 makes the ratio
        # exactly 1 for every case.
        rt_eval = max(rt, 0.02)
        m = evaluate_solution(
            {"positions": positions, "runtime": rt_eval}, baseline, constraints,
            b2b, p2b, pins, area_target, target_pos, median_runtime=rt_eval,
        )
        q = 1 + 0.5 * (max(0.0, m.hpwl_gap) + max(0.0, m.area_gap))
        v = math.exp(2.0 * m.violations_relative)
        cases.append(dict(
            idx=idx, n=n, feasible=bool(m.is_feasible),
            hpwl_gap=m.hpwl_gap, area_gap=m.area_gap,
            hpwl=m.hpwl_total, hpwl_base=m.hpwl_baseline,
            bbox=m.bbox_area, bbox_base=m.bbox_area_baseline,
            v_rel=m.violations_relative, n_soft=m.max_possible_violations,
            v_boundary=m.boundary_violations, v_grouping=m.grouping_violations,
            v_mib=m.mib_violations,
            overlaps=m.overlap_violations, area_viol=m.area_violations,
            dim_viol=m.dimension_violations,
            runtime=rt, cost=m.cost, quality=q, violation_factor=v,
        ))
        if idx % 20 == 0:
            print(f"  case {idx:>3} n={n:>3} feasible={m.is_feasible} "
                  f"hpwl {m.hpwl_gap:+.3f} area {m.area_gap:+.3f} V {m.violations_relative:.2f} "
                  f"cost {m.cost:.3f} ({rt*1e3:.0f} ms)")
    return cases


def import_official_json(path: Path):
    """Import the shipped optimizer_template_results.json (no violation breakdown)."""
    data = json.loads(path.read_text())
    cases = []
    for r in data["test_results"]:
        cases.append(dict(
            idx=r["test_id"], n=r["block_count"], feasible=bool(r["is_feasible"]),
            hpwl_gap=r["hpwl_gap"], area_gap=r["area_gap"],
            v_rel=r["violations_relative"], n_soft=None,
            v_boundary=None, v_grouping=None, v_mib=None,
            runtime=r["runtime_seconds"], cost=r["cost"],
            quality=1 + 0.5 * (max(0.0, r["hpwl_gap"]) + max(0.0, r["area_gap"])),
            violation_factor=math.exp(2.0 * r["violations_relative"]),
        ))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer")
    ap.add_argument("--from-json")
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--data-path", default=str(ROOT))
    args = ap.parse_args()

    VERSIONS.mkdir(exist_ok=True)
    t0 = time.time()
    if args.from_json:
        cases = import_official_json(Path(args.from_json))
        opt_name = Path(args.from_json).name
    else:
        if not args.optimizer:
            ap.error("need --optimizer or --from-json")
        cases = run_optimizer(Path(args.optimizer).resolve(), Path(args.data_path))
        opt_name = Path(args.optimizer).name

    costs = [c["cost"] for c in cases]
    blocks = [c["n"] for c in cases]
    total = compute_total_score(costs, blocks)
    rec = dict(
        id=args.id, name=args.name, notes=args.notes,
        date=datetime.datetime.now().isoformat(timespec="seconds"),
        optimizer=opt_name, git=git_hash(),
        total_score=total,
        num_feasible=sum(1 for c in cases if c["feasible"]),
        avg_runtime=sum(c.get("runtime", 0) for c in cases) / len(cases),
        max_runtime=max(c.get("runtime", 0) for c in cases),
        elapsed=time.time() - t0,
        cases=cases,
    )
    (VERSIONS / f"{args.id}.json").write_text(json.dumps(rec, indent=1))

    index_path = VERSIONS / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    index = [r for r in index if r["id"] != args.id]
    index.append(dict(id=args.id, name=args.name, date=rec["date"],
                      total_score=total, num_feasible=rec["num_feasible"],
                      avg_runtime=rec["avg_runtime"], notes=args.notes))
    index_path.write_text(json.dumps(index, indent=1))

    print(f"\n[{args.id}] {args.name}")
    print(f"  total score {total:.4f}   feasible {rec['num_feasible']}/100   "
          f"avg runtime {rec['avg_runtime']*1e3:.0f} ms")
    print(f"  saved {VERSIONS / (args.id + '.json')}")


if __name__ == "__main__":
    main()
