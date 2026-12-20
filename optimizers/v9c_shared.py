"""v9c: one size per compatible MIB, no co-location requirement.

Reject colliding candidates if there are clean alternatives. Keep the v8
repair fallback when every candidate collides.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v9b_spatial as spatial


class SharedOptimizer(spatial.SpatialOptimizer):
    fast = True

    @staticmethod
    def share_shapes(mib, fixed, pre, ws, hs, area):
        remaining = mib.copy()
        for ids in spatial.rerank.groups(mib):
            locked = ids[(fixed | pre)[ids]]
            free = ids[~(fixed | pre)[ids]]
            if not len(free):
                continue
            if len(locked):
                w, h = ws[locked[0]], hs[locked[0]]
                if np.any(ws[locked] != w) or np.any(hs[locked] != h):
                    continue
            else:
                if np.any(area[ids] != area[ids[0]]):
                    continue
                w = h = float(np.sqrt(area[ids[0]]))
            if w <= 0 or h <= 0 or np.any(abs(area[free]-w*h) > .01*area[free]):
                continue
            ws[free], hs[free] = w, h
            fixed[free] = True  # local packing flag only; cons stays unchanged
            remaining[ids] = 0  # now free to occupy different rows
        return remaining
