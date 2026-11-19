"""v4: analytic placement + free-space legalisation (no preplaced hull at all).

v1--v3 tiled every non-preplaced block into one rigid W x H rectangle and parked
it next to the bounding box of the preplaced blocks.  With scattered preplaced
blocks that box covers 78-91% of the ground-truth outline while the preplaced
blocks themselves only occupy 3-11% of the area, so the bounding box doubled.

v4 fixes the preplaced blocks, cuts the canvas into **free rectangles** around
them, assigns every other block to a free rectangle using the analytic
(quadratic wirelength) centres, and tiles each rectangle with rows.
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


class FreeSpaceOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False, slack: float = 1.03):
        super().__init__(verbose)
        self.slack = slack

    # ------------------------------------------------------------------ solve
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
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

        cx, cy = self._quadratic(n, w, h, b2b_connectivity, p2b_connectivity,
                                 pins_pos, x, y, c_pre)

        pre = [i for i in range(n) if c_pre[i]]
        free = [i for i in range(n) if not c_pre[i]]
        if not free:
            return [(x[i], y[i], w[i], h[i]) for i in range(n)]

        # ---- canvas ---------------------------------------------------------
        total = sum(area[i] for i in free)
        hx1 = max([x[i] + w[i] for i in pre] or [0.0])
        hy1 = max([y[i] + h[i] for i in pre] or [0.0])
        fxs = [cx[i] for i in free]
        fys = [cy[i] for i in free]
        aw = max(1e-6, max(fxs) - min(fxs))
        ah = max(1e-6, max(fys) - min(fys))
        aspect = max(0.45, min(2.2, aw / ah))
        W = max(hx1, math.sqrt(total * aspect))
        H = max(hy1, total / W)
        guard = 0
        while W * H < total * self.slack and guard < 200:
            W *= 1.02
            H = max(hy1, total / W)
            guard += 1

        # ---- free rectangles ------------------------------------------------
        rects = [(0.0, 0.0, W, H)]
        for i in sorted(pre, key=lambda k: -area[k]):
            rects = self._carve(rects, x[i], y[i], w[i], h[i])
        rects = [r for r in rects if r[2] > 1e-6 and r[3] > 1e-6]

        # ---- assign blocks to rectangles ------------------------------------
        cap = [r[2] * r[3] for r in rects]
        buckets = [[] for _ in rects]
        overflow = []
        for i in sorted(free, key=lambda k: -area[k]):
            best, best_score = None, None
            for k, r in enumerate(rects):
                if cap[k] < area[i] - 1e-9:
                    continue
                if c_fixed[i] and (r[2] < w[i] - 1e-9 or r[3] < h[i] - 1e-9):
                    continue
                rcx, rcy = r[0] + r[2] / 2, r[1] + r[3] / 2
                d = abs(rcx - cx[i]) + abs(rcy - cy[i])
                if (c_bnd[i] & 8) and r[1] < 1e-9:
                    d -= 0.4 * (r[2] + r[3])
                if (c_bnd[i] & 4) and abs(r[1] + r[3] - H) < 1e-6:
                    d -= 0.4 * (r[2] + r[3])
                if best is None or d < best_score:
                    best, best_score = k, d
            if best is None:
                overflow.append(i)
            else:
                buckets[best].append(i)
                cap[best] -= area[i]

        # ---- tile each rectangle -------------------------------------------
        for k, r in enumerate(rects):
            if buckets[k]:
                edge = ""
                if abs(r[1]) < 1e-9:
                    edge += "B"
                if abs(r[1] + r[3] - H) < 1e-6:
                    edge += "T"
                overflow.extend(self._tile_rect(r, buckets[k], area, w, h, x, y,
                                                c_fixed, c_clus, cx, cy, c_bnd, edge))

        # ---- overflow: rows above the canvas --------------------------------
        if overflow:
            top = max([y[i] + h[i] for i in range(n) if x[i] + w[i] > 0] or [0.0])
            top = max(top, max([y[i] + h[i] for i in pre] or [0.0]))
            for g in self._split(sorted(overflow, key=lambda i: (cy[i], cx[i])),
                                 area, max(1, int(round(math.sqrt(len(overflow)))))):
                fw = sum(w[i] for i in g if c_fixed[i])
                fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
                soft = sum(area[i] for i in g if not c_fixed[i])
                hh = max(fh, soft / max(1e-9, W - fw)) if soft > 0 else max(fh, 1e-6)
                cur_x = 0.0
                for i in g:
                    if c_fixed[i]:
                        x[i], y[i] = cur_x, top
                        cur_x += w[i]
                    else:
                        w[i] = area[i] / hh
                        h[i] = hh
                        x[i], y[i] = cur_x, top
                        cur_x += w[i]
                top += hh

        return [(x[i], y[i], w[i], h[i]) for i in range(n)]

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _carve(rects, bx, by, bw, bh):
        """Split the rectangle that contains the block into up to 4 free pieces."""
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
        if not done:  # numerically on a boundary: keep every rect as is
            return [r for r in rects if r[2] > 1e-6 and r[3] > 1e-6]
        return [r for r in out if r[2] > 1e-6 and r[3] > 1e-6]

    def _tile_rect(self, r, blocks, area, w, h, x, y, c_fixed, c_clus, cx, cy,
                   c_bnd=None, edge=""):
        rx, ry, rw, rh = r
        c_bnd = c_bnd if c_bnd is not None else np.zeros(1)

        def key(i):
            # blocks that need the rect's bottom edge float to the first row,
            # blocks that need its top edge sink to the last row
            bot = 0 if (c_bnd[i] & 8 and edge == "B") else 1
            top = 0 if (c_bnd[i] & 4 and edge == "T") else 1
            return (bot, top, c_clus[i] if c_clus[i] > 0 else 10 ** 6, cy[i], cx[i])

        seq = sorted(blocks, key=key)
        nrows = max(1, int(round(math.sqrt(len(seq)))))
        groups = self._split(seq, area, nrows)
        cur_y, leftover = ry, []
        for g in groups:
            fw = sum(w[i] for i in g if c_fixed[i])
            fh = max([h[i] for i in g if c_fixed[i]] or [0.0])
            soft = sum(area[i] for i in g if not c_fixed[i])
            free_w = rw - fw
            if free_w <= 1e-9 or fw > rw + 1e-9:
                leftover.extend(g)
                continue
            hh = max(fh, soft / free_w) if soft > 0 else fh
            if hh <= 1e-9 or cur_y + hh > ry + rh + 1e-6:
                leftover.extend(g)
                continue
            # left-needing blocks first, right-needing last
            g = sorted(g, key=lambda i: (0 if c_bnd[i] & 1 else (2 if c_bnd[i] & 2 else 1),
                                         cx[i]))
            cur_x = rx
            for i in g:
                if c_fixed[i]:
                    x[i], y[i] = cur_x, cur_y
                    cur_x += w[i]
                else:
                    w[i] = area[i] / hh
                    h[i] = hh
                    x[i], y[i] = cur_x, cur_y
                    cur_x += w[i]
            if g and (c_bnd[g[-1]] & 2):
                j = g[-1]
                x[j] = rx + rw - w[j]
            cur_y += hh
        return leftover

    @staticmethod
    def _split(order, area, nrows):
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

    # ------------------------------------------------------- quadratic solve
    def _quadratic(self, n, w, h, b2b, p2b, pins, px, py, c_pre):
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
        bx = np.zeros(m)
        by = np.zeros(m)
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
                bx[p] += wt * float(pins[pi][0])
                by[p] += wt * float(pins[pi][1])
        L += np.eye(m) * 1e-6
        try:
            solx = np.linalg.solve(L, bx)
            soly = np.linalg.solve(L, by)
        except np.linalg.LinAlgError:
            solx, soly = bx, by
        for b, k in idx.items():
            cx[b] = float(solx[k]); cy[b] = float(soly[k])
        return cx, cy
