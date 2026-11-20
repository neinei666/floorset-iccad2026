"""Bucket a saved inference run by block count and report the cost decomposition."""

from pathlib import Path as _Path
_PROJ = _Path(__file__).resolve().parents[2]
import json
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else str(_PROJ / "work" / "gnn" / "oracle_rows.json")
d = json.load(open(path))
cs = [c for c in d["cases"] if "cost" in c]
print(path, " total", round(d["total"], 4), " feasible", sum(c["feasible"] for c in cs), "/", len(cs))
print("buckets:")
for lo, hi in [(21, 40), (41, 60), (61, 80), (81, 100), (101, 125)]:
    s = [c for c in cs if lo <= c["n"] <= hi]
    if not s:
        continue
    print("  n %3d-%3d k=%2d  cost %.3f  hpwl %+.3f  area %+.3f  V %.3f  feas %d  rt %.0f ms"
          % (lo, hi, len(s), np.mean([c["cost"] for c in s]),
             np.mean([c["hpwl_gap"] for c in s]), np.mean([c["area_gap"] for c in s]),
             np.mean([c["v_rel"] for c in s]), sum(c["feasible"] for c in s),
             1000 * np.mean([c["rt"] for c in s])))
bad = [c for c in cs if not c["feasible"]]
if bad:
    print("infeasible:")
    for c in bad:
        print("  idx %d n=%d ov=%s area_v=%s dim_v=%s cost %.2f"
              % (c["idx"], c["n"], c.get("overlaps"), c.get("area_v"), c.get("dim_v"), c["cost"]))
worst = sorted(cs, key=lambda c: -c["cost"])[:6]
print("worst feasible:")
for c in worst:
    print("  idx %d n=%d cost %.2f hpwl %+.2f area %+.2f V %.2f"
          % (c["idx"], c["n"], c["cost"], c["hpwl_gap"], c["area_gap"], c["v_rel"]))
