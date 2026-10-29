"""v1: feasible but dumb baseline -- row tiling placed next to the preplaced hull.

Idea: all soft blocks get (w, h) with w*h = area exactly, fixed blocks keep their
input (w, h), preplaced blocks keep their input (x, y, w, h).  The remaining
blocks are grouped into rows and tiled; the tiled rectangle is then attached to
the cheapest side of the preplaced hull.

This is NOT meant to be good.  It is the first *feasible* point on the curve:
  - overlap free by construction
  - soft area exact
  - fixed / preplaced exact
so it should score < 10 everywhere, which the B*-tree template does not.
"""
import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch

_CONTEST = Path(__file__).resolve().parents[2] / "FloorSet" / "iccad2026contest"
if str(_CONTEST) not in sys.path:
    sys.path.insert(0, str(_CONTEST))

# The official CLI runs iccad2026_evaluate.py as __main__; importing it again by
# module name would create a *second* FloorplanOptimizer class and the evaluator's
# issubclass() check would reject us.  Reuse the already-loaded class when present.
try:
    import __main__ as _main

    FloorplanOptimizer = _main.FloorplanOptimizer
except (AttributeError, ImportError):  # running from our own runner
    from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402


class RowTilingOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False, rows_per_side: float = 1.0):
        super().__init__(verbose)
        self.rows_per_side = rows_per_side

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor = None,
    ) -> List[Tuple[float, float, float, float]]:
        n = block_count
        area = [max(1e-6, float(area_targets[i])) for i in range(n)]
        is_fixed = [bool(constraints[i, 0] != 0) for i in range(n)]
        is_pre = [bool(constraints[i, 1] != 0) for i in range(n)]

        w = [0.0] * n
        h = [0.0] * n
        for i in range(n):
            tw = th = -1.0
            if target_positions is not None:
                tw = float(target_positions[i, 2])
                th = float(target_positions[i, 3])
            if tw > 0 and th > 0:
                w[i], h[i] = tw, th
            else:
                w[i] = h[i] = math.sqrt(area[i])

        x = [0.0] * n
        y = [0.0] * n
        for i in range(n):
            if is_pre[i] and target_positions is not None:
                x[i] = float(target_positions[i, 0])
                y[i] = float(target_positions[i, 1])

        free = [i for i in range(n) if not is_pre[i]]
        if not free:
            return [(x[i], y[i], w[i], h[i]) for i in range(n)]

        # preplaced hull
        pre = [i for i in range(n) if is_pre[i]]
        if pre:
            hx0 = min(x[i] for i in pre)
            hy0 = min(y[i] for i in pre)
            hx1 = max(x[i] + w[i] for i in pre)
            hy1 = max(y[i] + h[i] for i in pre)
        else:
            hx0 = hy0 = hx1 = hy1 = 0.0

        total = sum(area[i] for i in free)
        nrows = max(2, int(round(math.sqrt(len(free)) * self.rows_per_side)))
        order = self._spectral_order(free, b2b_connectivity)

        # grow W until every row fits (rows contain width-fixed blocks)
        W = math.sqrt(total) * 1.15
        row_h = [0.0] * nrows
        for _ in range(6):
            groups = self._split(order, area, nrows)
            widths = []
            for g in groups:
                fw = sum(w[i] for i in g if is_fixed[i])
                fa = sum(area[i] for i in g if not is_fixed[i])
                fh = max([h[i] for i in g if is_fixed[i]] or [0.0])
                hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else fh
                widths.append(fw + (fa / hr if hr > 0 else 0.0))
                row_h[len(widths) - 1] = max(1e-6, hr)
            newW = max(widths)
            if newW <= W * 1.0001:
                W = newW
                break
            W = newW

        groups = self._split(order, area, nrows)
        H = 0.0
        row_y = []
        for k, g in enumerate(groups):
            fw = sum(w[i] for i in g if is_fixed[i])
            fa = sum(area[i] for i in g if not is_fixed[i])
            fh = max([h[i] for i in g if is_fixed[i]] or [0.0])
            hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else fh
            hr = max(hr, 1e-6)
            row_h[k] = hr
            row_y.append(H)
            H += hr

        # choose the side of the preplaced hull that yields the smallest bbox
        candidates = [
            (hx1, hy0),            # right
            (hx0 - W, hy0),        # left
            (hx0, hy1),            # top
            (hx0, hy0 - H),        # bottom
        ]
        best = None
        for ox, oy in candidates:
            bx0 = min(hx0, ox)
            by0 = min(hy0, oy)
            bx1 = max(hx1, ox + W)
            by1 = max(hy1, oy + H)
            a = (bx1 - bx0) * (by1 - by0)
            if best is None or a < best[0]:
                best = (a, ox, oy)
        ox, oy = best[1], best[2]

        for k, g in enumerate(groups):
            hr = row_h[k]
            cx = ox
            cy = oy + row_y[k]
            for i in g:
                if is_fixed[i]:
                    x[i] = cx
                    y[i] = cy
                    cx += w[i]
                else:
                    w[i] = area[i] / hr
                    h[i] = hr
                    x[i] = cx
                    y[i] = cy
                    cx += w[i]

        return [(x[i], y[i], w[i], h[i]) for i in range(n)]

    @staticmethod
    def _spectral_order(blocks, b2b_connectivity):
        """Fiedler-vector order of the block graph: connected blocks stay adjacent."""
        n = len(blocks)
        if n <= 3 or b2b_connectivity is None:
            return list(blocks)
        idx = {b: k for k, b in enumerate(blocks)}
        W = [[0.0] * n for _ in range(n)]
        for e in b2b_connectivity:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if i in idx and j in idx and i != j:
                a, b = idx[i], idx[j]
                W[a][b] += wt
                W[b][a] += wt
        deg = [sum(row) for row in W]
        L = [[(deg[a] if a == b else 0.0) - W[a][b] for b in range(n)] for a in range(n)]
        try:
            import numpy as np

            vals, vecs = np.linalg.eigh(np.array(L))
            v = vecs[:, 1]
            order = np.argsort(v)
            return [blocks[k] for k in order]
        except Exception:  # noqa: BLE001
            return list(blocks)

    @staticmethod
    def _split(order, area, nrows):
        total = sum(area[i] for i in order)
        cum, acc = [], 0.0
        for i in order:
            acc += area[i]
            cum.append(acc)
        bounds, prev = [0], 0
        n = len(order)
        for k in range(1, nrows):
            target = total * k / nrows
            lo, hi = prev + 1, n - (nrows - k)
            idx = lo
            while idx < hi and cum[idx - 1] < target:
                idx += 1
            bounds.append(idx)
            prev = idx
        bounds.append(n)
        return [order[bounds[k]:bounds[k + 1]] for k in range(nrows)]
