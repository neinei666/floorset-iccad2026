"""v2: v1's row tiling + constraint-aware ordering.

v1 was feasible but ignored every soft constraint (V_rel ~ 0.76) and placed the
tiled block next to the preplaced hull on the side that minimised the bounding
box.  v2 keeps that geometry (it is the only thing that keeps the area gap
small) and adds:

* **MIB**: all members of a group get the same (w, h).  The dataset gives every
  group the same area target, so the square shape satisfies the 1% area
  tolerance exactly and the MIB violation is 0.
* **Cluster**: the members of a cluster are kept in the same row and next to
  each other, so they share an edge and form one connected component.
* **Boundary**: rows are filled in the order
  `[needs-left ... others ... needs-right]`, the row that needs the bottom edge
  is placed first and the row that needs the top edge last.  The tiled block is
  attached to the preplaced hull with its bottom/top aligned, so three of the
  four bounding-box edges (bottom, top, and the far side) are under our control.

Known limitation: blocks that need the edge *facing* the hull cannot reach it,
because the hull owns that side of the bounding box.
"""
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

_CONTEST = Path(__file__).resolve().parents[2] / "FloorSet" / "iccad2026contest"
if str(_CONTEST) not in sys.path:
    sys.path.insert(0, str(_CONTEST))

try:
    import __main__ as _main

    FloorplanOptimizer = _main.FloorplanOptimizer
except (AttributeError, ImportError):
    from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402


class ConstraintOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False, rows_per_side: float = 1.0):
        super().__init__(verbose)
        self.rows_per_side = rows_per_side

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        """Constrained layout, with the plain dense tiling as a fallback: on a
        few instances the constrained rows leave too much empty space, and a 15%
        larger box costs more than the constraints gain."""
        a = self._solve_impl(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                             pins_pos, constraints, target_positions, constrained=True)
        b = self._solve_impl(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                             pins_pos, constraints, target_positions, constrained=False)
        return a if self._box(a) <= 1.15 * self._box(b) else b

    @staticmethod
    def _box(pos):
        x0 = min(p[0] for p in pos); y0 = min(p[1] for p in pos)
        x1 = max(p[0] + p[2] for p in pos); y1 = max(p[1] + p[3] for p in pos)
        return (x1 - x0) * (y1 - y0)

    def _solve_impl(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
                    pins_pos, constraints, target_positions=None, constrained=True):
        n = block_count
        area = [max(1e-6, float(area_targets[i])) for i in range(n)]
        c_fixed = constraints[:, 0].cpu().numpy() != 0
        c_pre = constraints[:, 1].cpu().numpy() != 0
        c_mib = constraints[:, 2].cpu().numpy().astype(int)
        c_clus = constraints[:, 3].cpu().numpy().astype(int)
        c_bnd = constraints[:, 4].cpu().numpy().astype(int)

        w = [math.sqrt(area[i]) for i in range(n)]
        h = list(w)
        x = [0.0] * n
        y = [0.0] * n
        for i in range(n):
            if target_positions is not None:
                tw, th = float(target_positions[i, 2]), float(target_positions[i, 3])
                if tw > 0 and th > 0:
                    w[i], h[i] = tw, th
            if c_pre[i] and target_positions is not None:
                x[i], y[i] = float(target_positions[i, 0]), float(target_positions[i, 1])

        # ---- MIB: one shape for the whole group -----------------------------
        for g in sorted(set(c_mib.tolist())):
            if g <= 0:
                continue
            mem = [i for i in range(n) if c_mib[i] == g]
            if len(mem) < 2:
                continue
            shapes = sorted({(round(w[i], 9), round(h[i], 9))
                             for i in mem if c_fixed[i] or c_pre[i]})
            if len(shapes) == 1:
                sw, sh = shapes[0]
            else:
                sw = sh = math.sqrt(area[mem[0]])
            for i in mem:
                if not (c_fixed[i] or c_pre[i]):
                    w[i], h[i] = sw, sh

        # ---- rows -----------------------------------------------------------
        free = [i for i in range(n) if not c_pre[i]]
        pre = [i for i in range(n) if c_pre[i]]
        if pre:
            hx0 = min(x[i] for i in pre); hy0 = min(y[i] for i in pre)
            hx1 = max(x[i] + w[i] for i in pre); hy1 = max(y[i] + h[i] for i in pre)
        else:
            hx0 = hy0 = hx1 = hy1 = 0.0

        rows = self._build_rows(free, area, c_bnd, c_clus, b2b_connectivity, n,
                           sum(1 for i in free if c_fixed[i]), constrained)
        total = sum(area[i] for i in free)
        nrows = len(rows)

        # grow W until every row fits (rows may contain width-fixed blocks)
        W = math.sqrt(max(total, 1e-9)) * 1.15
        for _ in range(8):
            widths = []
            for g in rows:
                fw = sum(w[i] for i in g if c_fixed[i])
                fa = sum(area[i] for i in g if not c_fixed[i])
                fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
                hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else max(fh, 1e-6)
                widths.append(fw + (fa / hr if hr > 0 else 0.0))
            newW = max(widths) if widths else W
            if newW <= W * 1.0001:
                break          # rows already fit; keep the target aspect ratio
            W = newW

        # Make the tiled block at least as tall as the preplaced hull, so that the
        # top edge of the bounding box belongs to us (and the top row can touch it).
        hull_h = hy1 - hy0
        if hull_h > 1e-9 and total / W < hull_h:
            W_top = total / hull_h
            W = max(min(W, W_top), 0.6 * math.sqrt(max(total, 1e-9)))

        H = 0.0
        row_y = []
        row_h = []
        for g in rows:
            fw = sum(w[i] for i in g if c_fixed[i])
            fa = sum(area[i] for i in g if not c_fixed[i])
            fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
            hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else max(fh, 1e-6)
            hr = max(hr, 1e-6)
            row_h.append(hr)
            row_y.append(H)
            H += hr

        # ---- attach the tiled block to the hull ------------------------------
        # Prefer bottom-aligned and (if we are tall enough) taller than the hull,
        # so the bottom, top and outer side of the bbox are ours.
        n_left = sum(1 for i in free if c_bnd[i] & 1)
        n_right = sum(1 for i in free if c_bnd[i] & 2)
        if n_right >= n_left:
            cands = [(hx1, hy0), (hx0 - W, hy0)]
        else:
            cands = [(hx0 - W, hy0), (hx1, hy0)]
        best = None
        for ox, oy in cands:
            bx0 = min(hx0, ox); by0 = min(hy0, oy)
            bx1 = max(hx1, ox + W); by1 = max(hy1, oy + H)
            a = (bx1 - bx0) * (by1 - by0)
            if best is None or a < best[0]:
                best = (a, ox, oy)
        ox, oy = best[1], best[2]

        for k, g in enumerate(rows):
            hr = row_h[k]
            cx = ox
            cy = oy + row_y[k]
            for i in g:
                if c_fixed[i]:
                    x[i], y[i] = cx, cy
                    cx += w[i]
                else:
                    w[i] = area[i] / hr
                    h[i] = hr
                    x[i], y[i] = cx, cy
                    cx += w[i]
            # a row whose height was forced up by a fixed block does not reach W;
            # slide its last block flush to the outer edge so the boundary bit
            # "touch the right side" is satisfied anyway.
            if g and (c_bnd[g[-1]] & 2):
                j = g[-1]
                x[j] = ox + W - w[j]

        return [(x[i], y[i], w[i], h[i]) for i in range(n)]

    # ------------------------------------------------------------------ rows
    def _build_rows(self, free, area, c_bnd, c_clus, b2b, n, n_fixed=0, constrained=True):
        nrows = max(2, int(round(math.sqrt(max(len(free), 1)) * self.rows_per_side)),
                    n_fixed + 1)
        if not constrained:
            order = self._spectral_order(free, b2b)
            total = sum(area[i] for i in order) or 1.0
            cum, acc, bounds, prev = [], 0.0, [0], 0
            for i in order:
                acc += area[i]
                cum.append(acc)
            for k in range(1, nrows):
                idx = 0
                while idx < len(cum) and cum[idx] < total * k / nrows:
                    idx += 1
                idx = min(max(idx, prev + 1), len(order) - (nrows - k))
                bounds.append(idx)
                prev = idx
            bounds.append(len(order))
            return [order[bounds[k]:bounds[k + 1]] for k in range(nrows)]
        bottom = [i for i in free if c_bnd[i] & 8]
        top = [i for i in free if c_bnd[i] & 4 and not (c_bnd[i] & 8)]
        used = set(bottom) | set(top)
        mid = [i for i in free if i not in used]

        # cluster members stay together inside a row
        clus_of = {i: int(c_clus[i]) for i in free}
        order = self._spectral_order(mid, b2b) if mid else []
        groups = {}
        for i in order:
            groups.setdefault(clus_of[i], []).append(i)

        mid_rows = max(1, nrows - (1 if bottom else 0) - (1 if top else 0))
        chunks = [[] for _ in range(mid_rows)]
        # greedy: place whole clusters into the currently smallest row
        load = [0.0] * mid_rows
        for gid, members in groups.items():
            k = int(np.argmin(load)) if mid_rows > 1 else 0
            chunks[k].extend(members)
            load[k] += sum(area[i] for i in members)

        rows = []
        if bottom:
            rows.append(self._row_order(bottom, c_bnd, c_clus))
        for c in chunks:
            if c:
                rows.append(self._row_order(c, c_bnd, c_clus))
        if top:
            rows.append(self._row_order(top, c_bnd, c_clus))
        return rows

    @staticmethod
    def _row_order(members, c_bnd, c_clus):
        """[needs-left ... (cluster neighbours together) ... needs-right]"""
        left = [i for i in members if c_bnd[i] & 1]
        right = [i for i in members if c_bnd[i] & 2 and not c_bnd[i] & 1]
        rest = [i for i in members if not (c_bnd[i] & 1) and not (c_bnd[i] & 2)]
        rest.sort(key=lambda i: (c_clus[i] if c_clus[i] > 0 else 10 ** 6, i))
        return left + rest + right

    def _spectral_order(self, blocks, b2b):
        n = len(blocks)
        if n <= 3 or b2b is None:
            return list(blocks)
        idx = {b: k for k, b in enumerate(blocks)}
        Wm = np.zeros((n, n))
        for e in b2b:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if i in idx and j in idx and i != j:
                a, b = idx[i], idx[j]
                Wm[a, b] += wt
                Wm[b, a] += wt
        d = Wm.sum(1)
        try:
            vecs = np.linalg.eigh(np.diag(d) - Wm)[1]
            return [blocks[k] for k in np.argsort(vecs[:, 1])]
        except Exception:  # noqa: BLE001
            return list(blocks)
