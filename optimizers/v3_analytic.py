"""v3: analytic placement (quadratic wirelength) + order-preserving legalisation.

Why this should beat v1/v2
--------------------------
The dataset draws each net with a probability/weight that decreases with the
ground-truth distance (measured Spearman -0.57, near pairs ~2x heavier).  So
minimising weighted HPWL is close to reconstructing the ground-truth geometry.
A quadratic (spring) placement solves that in closed form in ~1 ms:

    min  sum_ij w_ij |c_i - c_j|^2  +  sum_ip w_ip |c_i - p|^2
    =>   (L + diag(W_pin)) C = W_pin * P          (L = D - W, pins/preplaced as anchors)

The solution allows overlaps, so we legalise it: blocks are bucketed into rows by
their target y, ordered inside a row by their target x (so the relative order,
which is what HPWL really cares about, is preserved), and the row heights are
derived from the areas so that every row is exactly filled (zero wasted area).

Soft constraints reuse v2's machinery: bottom/top rows, left/right row ends,
identical MIB shapes, and the dense fallback.
"""
import math
import sys
from pathlib import Path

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


class AnalyticOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False, rows_per_side: float = 1.0):
        super().__init__(verbose)
        self.rows_per_side = rows_per_side

    # ---------------------------------------------------------------- solve
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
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

    # ------------------------------------------------------------- helpers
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

        # MIB: one shape per group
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

        # ---- analytic centres ------------------------------------------------
        cx, cy = self._quadratic(n, area, w, h, b2b_connectivity, p2b_connectivity,
                                 pins_pos, x, y, c_pre)

        # ---- rows ------------------------------------------------------------
        free = [i for i in range(n) if not c_pre[i]]
        pre = [i for i in range(n) if c_pre[i]]
        if pre:
            hx0 = min(x[i] for i in pre); hy0 = min(y[i] for i in pre)
            hx1 = max(x[i] + w[i] for i in pre); hy1 = max(y[i] + h[i] for i in pre)
        else:
            hx0 = hy0 = hx1 = hy1 = 0.0

        rows = self._rows_from_centres(free, area, cx, cy, c_bnd, c_clus,
                                       sum(1 for i in free if c_fixed[i]), constrained)
        total = sum(area[i] for i in free)

        # canvas aspect from the analytic bounding box
        fxs = [cx[i] for i in free] or [0.0]
        fys = [cy[i] for i in free] or [0.0]
        aw = max(1e-6, max(fxs) - min(fxs))
        ah = max(1e-6, max(fys) - min(fys))
        aspect = max(0.3, min(3.0, aw / ah))
        W = math.sqrt(max(total, 1e-9) * aspect)

        for _ in range(6):
            widths = []
            for g in rows:
                fw = sum(w[i] for i in g if c_fixed[i])
                fa = sum(area[i] for i in g if not c_fixed[i])
                fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
                hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else max(fh, 1e-6)
                widths.append(fw + (fa / hr if hr > 0 else 0.0))
            newW = max(widths) if widths else W
            if newW <= W * 1.0001:
                break
            W = newW

        row_h, row_y, H = [], [], 0.0
        for g in rows:
            fw = sum(w[i] for i in g if c_fixed[i])
            fa = sum(area[i] for i in g if not c_fixed[i])
            fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
            hr = max(fh, fa / max(1e-6, W - fw)) if fa > 0 else max(fh, 1e-6)
            hr = max(hr, 1e-6)
            row_h.append(hr)
            row_y.append(H)
            H += hr

        ox, oy = self._place_block(hx0, hy0, hx1, hy1, W, H, c_bnd, free)

        for k, g in enumerate(rows):
            hr = row_h[k]
            cxx = ox
            cyy = oy + row_y[k]
            for i in g:
                if c_fixed[i]:
                    x[i], y[i] = cxx, cyy
                    cxx += w[i]
                else:
                    w[i] = area[i] / hr
                    h[i] = hr
                    x[i], y[i] = cxx, cyy
                    cxx += w[i]
            if g and (c_bnd[g[-1]] & 2):
                j = g[-1]
                x[j] = ox + W - w[j]

        return [(x[i], y[i], w[i], h[i]) for i in range(n)]

    # ------------------------------------------------------- quadratic solve
    def _quadratic(self, n, area, w, h, b2b, p2b, pins, px, py, c_pre):
        free = [i for i in range(n) if not c_pre[i]]
        idx = {b: k for k, b in enumerate(free)}
        m = len(free)
        cx = [0.0] * n
        cy = [0.0] * n
        for i in range(n):
            if c_pre[i]:
                cx[i], cy[i] = px[i] + w[i] / 2, py[i] + h[i] / 2
        if m == 0:
            return cx, cy
        L = np.zeros((m, m))
        bx = np.zeros(m); by = np.zeros(m)
        for e in b2b:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if i < 0 or j < 0:
                continue
            if i in idx and j in idx:
                p, q = idx[i], idx[j]
                L[p, p] += wt; L[q, q] += wt
                L[p, q] -= wt; L[q, p] -= wt
            elif i in idx and c_pre[j]:
                p = idx[i]
                L[p, p] += wt
                bx[p] += wt * cx[j]; by[p] += wt * cy[j]
            elif j in idx and c_pre[i]:
                p = idx[j]
                L[p, p] += wt
                bx[p] += wt * cx[i]; by[p] += wt * cy[i]
        for e in p2b:
            pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
            if bi in idx and 0 <= pi < len(pins):
                p = idx[bi]
                L[p, p] += wt
                bx[p] += wt * float(pins[pi][0]); by[p] += wt * float(pins[pi][1])
        L += np.eye(m) * 1e-6
        try:
            solx = np.linalg.solve(L, bx)
            soly = np.linalg.solve(L, by)
        except np.linalg.LinAlgError:
            solx = bx; soly = by
        for b, k in idx.items():
            cx[b] = float(solx[k]); cy[b] = float(soly[k])
        return cx, cy

    # ------------------------------------------------------------- rows
    def _rows_from_centres(self, free, area, cx, cy, c_bnd, c_clus, n_fixed, constrained):
        nrows = max(2, int(round(math.sqrt(max(len(free), 1)) * self.rows_per_side)),
                    n_fixed + 1)
        if not constrained:
            order = sorted(free, key=lambda i: (cy[i], cx[i]))
            return self._split_balanced(order, area, nrows)

        bottom = [i for i in free if c_bnd[i] & 8]
        top = [i for i in free if c_bnd[i] & 4 and not (c_bnd[i] & 8)]
        used = set(bottom) | set(top)
        mid = [i for i in free if i not in used]
        mid.sort(key=lambda i: (cy[i], cx[i]))
        mid_rows = max(1, nrows - (1 if bottom else 0) - (1 if top else 0))
        chunks = self._split_balanced(mid, area, mid_rows)
        rows = []
        if bottom:
            rows.append(self._row_order(bottom, cx, c_bnd, c_clus))
        for c in chunks:
            if c:
                rows.append(self._row_order(c, cx, c_bnd, c_clus))
        if top:
            rows.append(self._row_order(top, cx, c_bnd, c_clus))
        return rows

    @staticmethod
    def _split_balanced(order, area, nrows):
        total = sum(area[i] for i in order) or 1.0
        cum, acc, bounds, prev = [], 0.0, [0], 0
        for i in order:
            acc += area[i]
            cum.append(acc)
        n = len(order)
        nrows = max(1, min(nrows, n))
        for k in range(1, nrows):
            target = total * k / nrows
            idx = prev + 1
            while idx < n - (nrows - k) and cum[idx - 1] < target:
                idx += 1
            bounds.append(idx)
            prev = idx
        bounds.append(n)
        return [order[bounds[k]:bounds[k + 1]] for k in range(nrows)]

    @staticmethod
    def _row_order(members, cx, c_bnd, c_clus):
        left = [i for i in members if c_bnd[i] & 1]
        right = [i for i in members if c_bnd[i] & 2 and not c_bnd[i] & 1]
        rest = sorted([i for i in members if not (c_bnd[i] & 1) and not (c_bnd[i] & 2)],
                      key=lambda i: (c_clus[i] if c_clus[i] > 0 else 10 ** 6, cx[i]))
        left.sort(key=lambda i: cx[i])
        right.sort(key=lambda i: cx[i])
        return left + rest + right

    # ------------------------------------------------------- attach to hull
    @staticmethod
    def _place_block(hx0, hy0, hx1, hy1, W, H, c_bnd, free):
        n_left = sum(1 for i in free if c_bnd[i] & 1)
        n_right = sum(1 for i in free if c_bnd[i] & 2)
        cands = [(hx1, hy0), (hx0 - W, hy0)] if n_right >= n_left else [(hx0 - W, hy0), (hx1, hy0)]
        best = None
        for ox, oy in cands:
            bx0 = min(hx0, ox); by0 = min(hy0, oy)
            bx1 = max(hx1, ox + W); by1 = max(hy1, oy + H)
            a = (bx1 - bx0) * (by1 - by0)
            if best is None or a < best[0]:
                best = (a, ox, oy)
        return best[1], best[2]
