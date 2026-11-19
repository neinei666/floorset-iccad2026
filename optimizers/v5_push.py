"""v5: analytic centres + "push" legalisation (no rows, no hull, no decomposition).

Idea: place every block as close as possible to its quadratic-placement centre,
largest first. If the target position collides, search outwards in rings until a
free spot is found. Preplaced blocks are just obstacles at their fixed places, so
the layout naturally weaves between them -- there is no bounding box around them
and nothing is parked outside.

Block shape starts as a square sqrt(area) (area exact).  After placement a short
compaction pass slides every block towards the lower-left until it touches
something, which removes most of the white space.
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


class PushOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False, rings: int = 60, compact: int = 2):
        super().__init__(verbose)
        self.rings = rings
        self.compact_passes = compact

    # ------------------------------------------------------------------ solve
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        n = block_count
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

        # MIB: identical shapes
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

        # ---- push placement --------------------------------------------------
        placed = [(x[i], y[i], w[i], h[i], i) for i in range(n) if c_pre[i]]
        order = sorted([i for i in range(n) if not c_pre[i]], key=lambda i: -area[i])
        for i in order:
            wi, hi = w[i], h[i]
            tx, ty = cx[i] - wi / 2, cy[i] - hi / 2
            spot = self._find_spot(placed, tx, ty, wi, hi, math.sqrt(area[i]))
            x[i], y[i] = spot
            placed.append((x[i], y[i], wi, hi, i))

        # ---- compaction: slide towards the lower-left -------------------------
        for _ in range(self.compact_passes):
            for i in order:
                self._slide(x, y, w, h, i, [k for k in range(n) if k != i])

        return [(x[i], y[i], w[i], h[i]) for i in range(n)]

    # ------------------------------------------------------------- geometry
    @staticmethod
    def _free(placed, px, py, pw, ph):
        for (qx, qy, qw, qh, _) in placed:
            if (px < qx + qw - 1e-7 and px + pw > qx + 1e-7 and
                    py < qy + qh - 1e-7 and py + ph > qy + 1e-7):
                return False
        return True

    def _find_spot(self, placed, tx, ty, bw, bh, scale):
        if self._free(placed, tx, ty, bw, bh):
            return tx, ty
        step = max(0.35 * scale, 1e-3)
        for r in range(1, self.rings + 1):
            rad = r * step
            for k in range(max(8, 4 * r)):
                ang = 2 * math.pi * k / max(8, 4 * r)
                px = tx + rad * math.cos(ang)
                py = ty + rad * math.sin(ang)
                if self._free(placed, px, py, bw, bh):
                    return px, py
        top = max([qy + qh for (_, qy, _, qh, _) in placed] or [0.0])
        return 0.0, top

    def _slide(self, x, y, w, h, i, others):
        moved = False
        ny = 0.0
        for k in others:
            if (x[k] < x[i] + w[i] - 1e-7 and x[k] + w[k] > x[i] + 1e-7 and
                    y[k] + h[k] <= y[i] + 1e-7):
                ny = max(ny, y[k] + h[k])
        if ny < y[i] - 1e-9:
            y[i] = ny
            moved = True
        nx = 0.0
        for k in others:
            if (y[k] < y[i] + h[i] - 1e-7 and y[k] + h[k] > y[i] + 1e-7 and
                    x[k] + w[k] <= x[i] + 1e-7):
                nx = max(nx, x[k] + w[k])
        if nx < x[i] - 1e-9:
            x[i] = nx
            moved = True
        return moved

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
