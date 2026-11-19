"""v7: LSE wirelength + soft-constraint terms inside the analytic placement.

Stage 1 (new): instead of minimising the quadratic wirelength, minimise a smooth
log-sum-exp approximation of HPWL

    |d|  ~  (1/gamma) * log( 2 cosh(gamma*d) )        (gradient = tanh(gamma*d))

plus two constraint terms that behave like extra springs:

    boundary :  for a block that must touch the left edge,  lambda_b*(x_i - x_min)^2
                (and the analogue for right / top / bottom; corners get two terms)
                x_min/x_max are the current bounding box -> the term pulls the
                block onto the edge of the packing.
    grouping :  lambda_g * |c_i - c_j|^2 for every pair inside a cluster, which
                pulls cluster mates together so the legaliser can abut them.
    MIB      :  handled by giving the members one shape (unchanged).

The optimiser starts from the quadratic solution (a good warm start) and runs a
few hundred Adam steps on the free centres.  Everything downstream (row or
treemap legalisation, portfolio choice) is inherited from v6.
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

import v3_analytic as _v3  # noqa: E402
import v6_hybrid as _v6  # noqa: E402


class LSEOptimizer(_v6.HybridOptimizer):
    def __init__(self, verbose: bool = False, gamma_scale: float = 0.25,
                 lam_boundary: float = 3e-4, lam_group: float = 1.5e-4,
                 lam_spread: float = 2e-3, iters: int = 350, lr: float = 3.0):
        super().__init__(verbose)
        self.gamma_scale = gamma_scale
        self.lam_boundary = lam_boundary
        self.lam_group = lam_group
        self.lam_spread = lam_spread
        self.iters = iters
        self.lr = lr
        # route both legalisers through the LSE centres
        self.rows._quadratic = self._lse_centers
        self._ctx = None

    # ------------------------------------------------------------------ solve
    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        n = block_count
        area = [max(1e-6, float(area_targets[i])) for i in range(n)]
        w = [math.sqrt(area[i]) for i in range(n)]
        h = list(w)
        for i in range(n):
            if target_positions is not None:
                tw, th = float(target_positions[i, 2]), float(target_positions[i, 3])
                if tw > 0 and th > 0:
                    w[i], h[i] = tw, th
        self._ctx = dict(w=w, h=h, area=area,
                         bnd=constraints[:, 4].cpu().numpy().astype(int),
                         clus=constraints[:, 3].cpu().numpy().astype(int))
        lse = super().solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                            pins_pos, constraints, target_positions)
        # keep the plain quadratic layout as a candidate: on a few small instances
        # the LSE/spreading centres legalise worse than the quadratic ones.
        quad = _v3.AnalyticOptimizer(self.verbose).solve(
            block_count, area_targets, b2b_connectivity, p2b_connectivity,
            pins_pos, constraints, target_positions)
        base = max(self._hpwl(quad, b2b_connectivity, p2b_connectivity, pins_pos,
                              block_count) / 0.39, 1e-6)
        area_est = sum(max(1e-6, float(area_targets[i])) for i in range(block_count)) / 0.97

        def proxy(p):
            hh = self._hpwl(p, b2b_connectivity, p2b_connectivity, pins_pos, block_count)
            vv = self._v_rel(p, constraints, block_count)
            return (1 + 0.5 * (hh / base + self._box(p) / area_est)) * math.exp(2.0 * vv)

        cands = [lse, quad]
        valid = [self._valid(c, block_count) for c in cands]
        if valid[0] != valid[1]:
            return cands[0] if valid[0] else cands[1]
        return cands[0] if proxy(cands[0]) <= proxy(cands[1]) else cands[1]

    # ------------------------------------------------------------- LSE solver
    def _lse_centers(self, n, area, w, h, b2b, p2b, pins, px, py, c_pre):
        cx0, cy0 = _v3.AnalyticOptimizer._quadratic(self.rows, n, area, w, h,
                                                b2b, p2b, pins, px, py, c_pre)
        free = [i for i in range(n) if not c_pre[i]]
        if not free:
            return cx0, cy0
        idx = {b: k for k, b in enumerate(free)}
        m = len(free)
        cx = np.array([cx0[i] for i in free], dtype=float)
        cy = np.array([cy0[i] for i in free], dtype=float)
        wf = np.array([w[i] for i in free])
        hf = np.array([h[i] for i in free])

        # pairwise terms: (a, b, weight) with b = -1 meaning "anchor"
        pairs, anchors = [], []
        for e in b2b:
            i, j, wt = int(e[0]), int(e[1]), float(e[2])
            if i < 0 or j < 0:
                continue
            if i in idx and j in idx:
                pairs.append((idx[i], idx[j], wt))
            elif i in idx and c_pre[j]:
                anchors.append((idx[i], cx0[j], cy0[j], wt))
            elif j in idx and c_pre[i]:
                anchors.append((idx[j], cx0[i], cy0[i], wt))
        for e in p2b:
            pi, bi, wt = int(e[0]), int(e[1]), float(e[2])
            if bi in idx and 0 <= pi < len(pins):
                anchors.append((idx[bi], float(pins[pi][0]), float(pins[pi][1]), wt))
        A = np.array(pairs, dtype=float) if pairs else np.zeros((0, 3))
        B = np.array(anchors, dtype=float) if anchors else np.zeros((0, 4))

        # soft constraints
        bnd = self._ctx["bnd"]
        clus = self._ctx["clus"]
        left = [idx[i] for i in free if bnd[i] & 1]
        right = [idx[i] for i in free if bnd[i] & 2]
        top = [idx[i] for i in free if bnd[i] & 4]
        bot = [idx[i] for i in free if bnd[i] & 8]
        clus_pairs = []
        for g in sorted(set(clus.tolist())):
            if g <= 0:
                continue
            mem = [idx[i] for i in free if clus[i] == g]
            for a in range(len(mem)):
                for b in range(a + 1, len(mem)):
                    clus_pairs.append((mem[a], mem[b]))
        CP = np.array(clus_pairs, dtype=int) if clus_pairs else np.zeros((0, 2), dtype=int)

        # preplaced centres contribute to the bounding box
        pre_cx = np.array([cx0[i] for i in range(n) if c_pre[i]], dtype=float)
        pre_cy = np.array([cy0[i] for i in range(n) if c_pre[i]], dtype=float)
        pre_w = np.array([w[i] for i in range(n) if c_pre[i]], dtype=float)
        pre_h = np.array([h[i] for i in range(n) if c_pre[i]], dtype=float)

        scale = max(1e-6, float(np.mean(wf)))
        gamma = self.gamma_scale / scale
        lb = self.lam_boundary
        lg = self.lam_group
        ls = self.lam_spread

        # spread term: push apart centres whose half-size discs overlap
        rad = np.sqrt(np.array([area[i] for i in free])) / 2.0
        Iu, Ju = np.triu_indices(m, 1)
        ri, rj = rad[Iu], rad[Ju]

        mx = np.zeros(m); my = np.zeros(m)
        vx = np.zeros(m); vy = np.zeros(m)
        b1, b2 = 0.9, 0.999
        for it in range(1, self.iters + 1):
            gx = np.zeros(m); gy = np.zeros(m)
            if len(A):
                a = A[:, 0].astype(int); b = A[:, 1].astype(int); ww = A[:, 2]
                dx = cx[a] - cx[b]; dy = cy[a] - cy[b]
                tx = np.tanh(gamma * dx) * ww
                ty = np.tanh(gamma * dy) * ww
                np.add.at(gx, a, tx); np.add.at(gx, b, -tx)
                np.add.at(gy, a, ty); np.add.at(gy, b, -ty)
            if len(B):
                a = B[:, 0].astype(int); ax = B[:, 1]; ay = B[:, 2]; ww = B[:, 3]
                np.add.at(gx, a, ww * np.tanh(gamma * (cx[a] - ax)))
                np.add.at(gy, a, ww * np.tanh(gamma * (cy[a] - ay)))
            # bounding box (values only; gradients ignore the argmin/argmax)
            xs0 = min((cx - wf / 2).min(), (pre_cx - pre_w / 2).min()) if len(pre_cx) else (cx - wf / 2).min()
            xs1 = max((cx + wf / 2).max(), (pre_cx + pre_w / 2).max()) if len(pre_cx) else (cx + wf / 2).max()
            ys0 = min((cy - hf / 2).min(), (pre_cy - pre_h / 2).min()) if len(pre_cy) else (cy - hf / 2).min()
            ys1 = max((cy + hf / 2).max(), (pre_cy + pre_h / 2).max()) if len(pre_cy) else (cy + hf / 2).max()
            for k in left:
                gx[k] += 2 * lb * ((cx[k] - wf[k] / 2) - xs0)
            for k in right:
                gx[k] += 2 * lb * ((cx[k] + wf[k] / 2) - xs1)
            for k in bot:
                gy[k] += 2 * lb * ((cy[k] - hf[k] / 2) - ys0)
            for k in top:
                gy[k] += 2 * lb * ((cy[k] + hf[k] / 2) - ys1)
            if len(CP):
                a = CP[:, 0]; b = CP[:, 1]
                dx = cx[a] - cx[b]; dy = cy[a] - cy[b]
                np.add.at(gx, a, 2 * lg * dx); np.add.at(gx, b, -2 * lg * dx)
                np.add.at(gy, a, 2 * lg * dy); np.add.at(gy, b, -2 * lg * dy)
            if ls > 0 and len(Iu):
                dx = cx[Iu] - cx[Ju]; dy = cy[Iu] - cy[Ju]
                d = np.sqrt(dx * dx + dy * dy) + 1e-9
                ov = np.maximum(0.0, ri + rj - d)
                coef = -2.0 * ls * ov / d
                dxc = coef * dx; dyc = coef * dy
                np.add.at(gx, Iu, dxc); np.add.at(gx, Ju, -dxc)
                np.add.at(gy, Iu, dyc); np.add.at(gy, Ju, -dyc)
            mx = b1 * mx + (1 - b1) * gx
            my = b1 * my + (1 - b1) * gy
            vx = b2 * vx + (1 - b2) * gx * gx
            vy = b2 * vy + (1 - b2) * gy * gy
            mhx = mx / (1 - b1 ** it); mhy = my / (1 - b1 ** it)
            vhx = vx / (1 - b2 ** it); vhy = vy / (1 - b2 ** it)
            step = self.lr / (1 + 0.01 * it)
            cx -= step * mhx / (np.sqrt(vhx) + 1e-8)
            cy -= step * mhy / (np.sqrt(vhy) + 1e-8)

        out_x = list(cx0); out_y = list(cy0)
        for b, k in idx.items():
            out_x[b] = float(cx[k]); out_y[b] = float(cy[k])
        return out_x, out_y
