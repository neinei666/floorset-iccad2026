"""v6: portfolio of two legalisers on the same analytic centres.

A) rows  (v3): zero-waste rows parked next to the preplaced blocks -- good HPWL,
   bad area when the preplaced blocks are scattered.
B) treemap (new): carve the canvas around the preplaced blocks, place the fixed
   blocks first (exact dims), then recursively bisect the remaining free
   rectangles along the analytic coordinates.  Density is ~1 inside a rectangle,
   so the area is much better on large instances.

Both are feasible; `solve` picks the one with the lower proxy
    hpwl / hpwl_est + area / area_est
where hpwl_est is estimated from the analytic solution (its HPWL is ~0.39x GT)
and area_est = total_area / 0.97 (the GT fill rate).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

_CONTEST = Path(__file__).resolve().parents[2] / "FloorSet" / "iccad2026contest"
if str(_CONTEST) not in sys.path:
    sys.path.insert(0, str(_CONTEST))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import __main__ as _main

    FloorplanOptimizer = _main.FloorplanOptimizer
except (AttributeError, ImportError):
    from iccad2026_evaluate import FloorplanOptimizer  # noqa: E402

import v3_analytic as _v3  # noqa: E402  (module import: keep dir() clean)


class HybridOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        self.rows = _v3.AnalyticOptimizer(verbose)

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        a = self.rows.solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                            pins_pos, constraints, target_positions)
        b, hpwl_est = self._treemap(block_count, area_targets, b2b_connectivity,
                                    p2b_connectivity, pins_pos, constraints,
                                    target_positions)
        total = sum(max(1e-6, float(area_targets[i])) for i in range(block_count))
        area_est = total / 0.97
        hpwl_base = max(hpwl_est / 0.39, 1e-6)

        def proxy(pos):
            h = self._hpwl(pos, b2b_connectivity, p2b_connectivity, pins_pos, block_count)
            a_ = self._box(pos)
            v = self._v_rel(pos, constraints, block_count)
            quality = 1 + 0.5 * (h / hpwl_base + a_ / area_est)
            return quality * math.exp(2.0 * v)

        va = self._valid(a, block_count)
        vb = self._valid(b, block_count)
        if va != vb:
            return a if va else b
        pa, pb = proxy(a), proxy(b)
        return a if pa <= pb else b

    @staticmethod
    def _valid(pos, n, eps=1e-6):
        """Cheap feasibility check: positive sizes and no overlapping pair."""
        for i in range(n):
            xi, yi, wi, hi = pos[i]
            if wi <= 0 or hi <= 0:
                return False
            for j in range(i + 1, n):
                xj, yj, wj, hj = pos[j]
                if (min(xi + wi, xj + wj) - max(xi, xj) > eps and
                        min(yi + hi, yj + hj) - max(yi, yj) > eps):
                    return False
        return True

    # ------------------------------------------------------ constraint check
    @staticmethod
    def _v_rel(pos, constraints, n):
        """Mirror of the official soft-violation ratio (boundary/grouping/MIB)."""
        if constraints is None or len(constraints) < n:
            return 0.0
        c_mib = constraints[:n, 2].cpu().numpy().astype(int)
        c_clus = constraints[:n, 3].cpu().numpy().astype(int)
        c_bnd = constraints[:n, 4].cpu().numpy().astype(int)

        x0 = min(p[0] for p in pos); y0 = min(p[1] for p in pos)
        x1 = max(p[0] + p[2] for p in pos); y1 = max(p[1] + p[3] for p in pos)
        eps = 1e-6

        n_boundary = int((c_bnd != 0).sum())
        n_soft = n_boundary
        for gid in sorted(set(c_clus.tolist())):
            if gid > 0:
                n_soft += max(0, int((c_clus == gid).sum()) - 1)
        for gid in sorted(set(c_mib.tolist())):
            if gid > 0:
                n_soft += max(0, int((c_mib == gid).sum()) - 1)
        if n_soft <= 0:
            return 0.0

        bad_b = 0
        for i in range(n):
            code = int(c_bnd[i])
            if code == 0:
                continue
            px, py, pw, ph = pos[i]
            ok = True
            if code & 1 and abs(px - x0) > eps:
                ok = False
            if code & 2 and abs(px + pw - x1) > eps:
                ok = False
            if code & 4 and abs(py + ph - y1) > eps:
                ok = False
            if code & 8 and abs(py - y0) > eps:
                ok = False
            if not ok:
                bad_b += 1

        bad_g = 0
        for gid in sorted(set(c_clus.tolist())):
            if gid <= 0:
                continue
            mem = [i for i in range(n) if c_clus[i] == gid]
            comp = len(mem)
            parent = list(range(len(mem)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            for a in range(len(mem)):
                for b in range(a + 1, len(mem)):
                    if HybridOptimizer._abut(pos[mem[a]], pos[mem[b]]):
                        ra, rb = find(a), find(b)
                        if ra != rb:
                            parent[ra] = rb
                            comp -= 1
            bad_g += max(0, comp - 1)

        bad_m = 0
        for gid in sorted(set(c_mib.tolist())):
            if gid <= 0:
                continue
            mem = [i for i in range(n) if c_mib[i] == gid]
            shapes = {(round(pos[i][2], 4), round(pos[i][3], 4)) for i in mem}
            bad_m += max(0, len(shapes) - 1)

        return (bad_b + bad_g + bad_m) / n_soft

    @staticmethod
    def _abut(p, q, eps=1e-6):
        px, py, pw, ph = p
        qx, qy, qw, qh = q
        yov = min(py + ph, qy + qh) - max(py, qy)
        xov = min(px + pw, qx + qw) - max(px, qx)
        if yov > eps and (abs(px + pw - qx) < eps or abs(qx + qw - px) < eps):
            return True
        if xov > eps and (abs(py + ph - qy) < eps or abs(qy + qh - py) < eps):
            return True
        return False

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _box(pos):
        x0 = min(p[0] for p in pos); y0 = min(p[1] for p in pos)
        x1 = max(p[0] + p[2] for p in pos); y1 = max(p[1] + p[3] for p in pos)
        return (x1 - x0) * (y1 - y0)

    @staticmethod
    def _hpwl(pos, b2b, p2b, pins, n):
        tot = 0.0
        for e in b2b:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if 0 <= i < n and 0 <= j < n:
                tot += wt * (abs(pos[i][0] + pos[i][2] / 2 - pos[j][0] - pos[j][2] / 2) +
                             abs(pos[i][1] + pos[i][3] / 2 - pos[j][1] - pos[j][3] / 2))
        for e in p2b:
            pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
            if 0 <= bi < n and 0 <= pi < len(pins):
                tot += wt * (abs(pos[bi][0] + pos[bi][2] / 2 - float(pins[pi][0])) +
                             abs(pos[bi][1] + pos[bi][3] / 2 - float(pins[pi][1])))
        return tot

    # ------------------------------------------------------------ treemap
    def _treemap(self, n, area_targets, b2b, p2b, pins, constraints, target_positions):
        area = [max(1e-6, float(area_targets[i])) for i in range(n)]
        c_fixed = constraints[:, 0].cpu().numpy() != 0
        c_pre = constraints[:, 1].cpu().numpy() != 0
        c_mib = constraints[:, 2].cpu().numpy().astype(int)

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

        cx, cy = self.rows._quadratic(n, area, w, h, b2b, p2b, pins, x, y, c_pre)
        hpwl_est = self._hpwl([(cx[i], cy[i], 0, 0) for i in range(n)],
                              b2b, p2b, pins, n)

        pre = [i for i in range(n) if c_pre[i]]
        free = [i for i in range(n) if not c_pre[i]]
        if not free:
            return [(x[i], y[i], w[i], h[i]) for i in range(n)], hpwl_est

        total = sum(area[i] for i in free)
        hx1 = max([x[i] + w[i] for i in pre] or [0.0])
        hy1 = max([y[i] + h[i] for i in pre] or [0.0])
        fxs = [cx[i] for i in free]; fys = [cy[i] for i in free]
        aw = max(1e-6, max(fxs) - min(fxs)); ah = max(1e-6, max(fys) - min(fys))
        aspect = max(0.45, min(2.2, aw / ah))
        W = max(hx1, math.sqrt(total * aspect))
        H = max(hy1, total / W)
        for _ in range(200):
            if W * H >= total * 1.02:
                break
            W *= 1.02
            H = max(hy1, total / W)

        # carve the preplaced blocks out of the canvas
        rects = [(0.0, 0.0, W, H)]
        for i in sorted(pre, key=lambda k: -area[k]):
            rects = self._carve(rects, x[i], y[i], w[i], h[i])
        rects = [r for r in rects if r[2] > 1e-6 and r[3] > 1e-6]

        # fixed blocks: place first at a rectangle corner, then split the rest
        fixed = [i for i in free if c_fixed[i]]
        soft = [i for i in free if not c_fixed[i]]
        leftover = []
        for i in sorted(fixed, key=lambda k: -area[k]):
            best = None
            for k, r in enumerate(rects):
                if r[2] >= w[i] - 1e-9 and r[3] >= h[i] - 1e-9:
                    d = abs(r[0] + r[2] / 2 - cx[i]) + abs(r[1] + r[3] / 2 - cy[i])
                    if best is None or d < best[0]:
                        best = (d, k)
            if best is None:
                leftover.append(i)
                continue
            k = best[1]
            rx, ry, rw, rh = rects.pop(k)
            x[i], y[i] = rx, ry
            if rw - w[i] > 1e-6:
                rects.append((rx + w[i], ry, rw - w[i], rh))
            if rh - h[i] > 1e-6:
                rects.append((rx, ry + h[i], w[i], rh - h[i]))
            rects = [r for r in rects if r[2] > 1e-6 and r[3] > 1e-6]

        # soft blocks: assign to the nearest rectangle, then treemap inside it
        buckets = [[] for _ in rects]
        cap = [r[2] * r[3] for r in rects]
        leftover = []
        for i in sorted(soft, key=lambda k: -area[k]):
            best, bs = None, None
            for k, r in enumerate(rects):
                if cap[k] < area[i] - 1e-9:
                    continue
                d = abs(r[0] + r[2] / 2 - cx[i]) + abs(r[1] + r[3] / 2 - cy[i])
                if best is None or d < bs:
                    best, bs = k, d
            if best is None:
                leftover.append(i)
            else:
                buckets[best].append(i)
                cap[best] -= area[i]

        for k, r in enumerate(rects):
            if buckets[k]:
                leftover.extend(self._tree(r, buckets[k], area, w, h, x, y, cx, cy,
                                           c_fixed, constraints[:n, 3].cpu().numpy().astype(int),
                                           constraints[:n, 4].cpu().numpy().astype(int)))
        if leftover:
            top = max([y[i] + h[i] for i in range(n) if x[i] + w[i] > 0] or [0.0])
            top = max(top, max([y[i] + h[i] for i in pre] or [0.0]))
            cur = 0.0
            row_h = math.sqrt(sum(area[i] for i in leftover) / max(W, 1e-6))
            for i in sorted(leftover, key=lambda k: -area[k]):
                if cur + area[i] / row_h > W:
                    top += row_h
                    cur = 0.0
                h[i] = row_h
                w[i] = area[i] / row_h
                x[i], y[i] = cur, top
                cur += w[i]
        return [(x[i], y[i], w[i], h[i]) for i in range(n)], hpwl_est

    @staticmethod
    def _carve(rects, bx, by, bw, bh):
        out, done = [], False
        for (rx, ry, rw, rh) in rects:
            inside = (rx - 1e-9 <= bx and by >= ry - 1e-9 and
                      bx + bw <= rx + rw + 1e-9 and by + bh <= ry + rh + 1e-9)
            if done or not inside:
                out.append((rx, ry, rw, rh))
                continue
            done = True
            if bx > rx + 1e-9:
                out.append((rx, ry, bx - rx, rh))
            if bx + bw < rx + rw - 1e-9:
                out.append((bx + bw, ry, rx + rw - (bx + bw), rh))
            if by > ry + 1e-9:
                out.append((bx, ry, bw, by - ry))
            if by + bh < ry + rh - 1e-9:
                out.append((bx, by + bh, bw, ry + rh - (by + bh)))
        if not done:
            return [r for r in rects if r[2] > 1e-6 and r[3] > 1e-6]
        return [r for r in out if r[2] > 1e-6 and r[3] > 1e-6]

    def _tree(self, rect, blocks, area, w, h, x, y, cx, cy, c_fixed, c_clus, c_bnd):
        leftover = []
        # shrink the rectangle to exactly the area of its blocks (zero waste)
        S = sum(area[i] for i in blocks)
        rx, ry, rw, rh = rect
        if rw * rh > S * 1.0000001:
            if rw >= rh:
                rw = max(S / rh, 1e-6)
            else:
                rh = max(S / rw, 1e-6)
        rect = (rx, ry, rw, rh)
        stack = [(blocks, rect)]
        while stack:
            blks, (rx, ry, rw, rh) = stack.pop()
            if not blks:
                continue
            if len(blks) == 1:
                i = blks[0]
                if c_fixed[i]:
                    leftover.append(i)
                    continue
                w[i], h[i] = rw, rh
                x[i], y[i] = rx, ry
                continue
            total = sum(area[i] for i in blks)
            if rw >= rh:
                # blocks that need the left/right edge go to the extremes,
                # cluster mates stay together
                order = sorted(blks, key=lambda i: (
                    0 if c_bnd[i] & 1 else (2 if c_bnd[i] & 2 else 1),
                    c_clus[i] if c_clus[i] > 0 else 10 ** 6,
                    cx[i]))
            else:
                order = sorted(blks, key=lambda i: (
                    0 if c_bnd[i] & 8 else (2 if c_bnd[i] & 4 else 1),
                    c_clus[i] if c_clus[i] > 0 else 10 ** 6,
                    cy[i]))
            acc, cut, best = 0.0, 1, None
            for k in range(1, len(order)):
                acc += area[order[k - 1]]
                d = abs(acc - total / 2)
                if best is None or d < best:
                    best, cut = d, k
            left, right = order[:cut], order[cut:]
            frac = sum(area[i] for i in left) / total
            if rw >= rh:
                stack.append((left, (rx, ry, rw * frac, rh)))
                stack.append((right, (rx + rw * frac, ry, rw * (1 - frac), rh)))
            else:
                stack.append((left, (rx, ry, rw, rh * frac)))
                stack.append((right, (rx, ry + rh * frac, rw, rh * (1 - frac))))
        return leftover
