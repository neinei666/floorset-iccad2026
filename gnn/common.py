"""Shared constants, data access and geometry helpers for the Stage-2 GNN pipeline.

Everything in `work/gnn/` builds on this module: it owns the data roots, the
sequence-pair <-> rectangle-geometry conversions, and the mapping between a
sequence pair and the four possible relative placements of a block pair.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent.parent          # D:\eda_project\work
ROOT = WORK.parent / "FloorSet"                        # D:\eda_project\FloorSet
CONT = ROOT / "iccad2026contest"
GNN_DIR = Path(__file__).resolve().parent
DATA_DIR = GNN_DIR / "data"
CKPT_DIR = GNN_DIR / "ckpt"

_BOOTSTRAPPED = False

for _p in (str(ROOT), str(CONT), str(WORK), str(GNN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def bootstrap():
    """chdir to the official repo root (its loaders resolve the data as './')."""
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED:
        os.chdir(ROOT)
        _BOOTSTRAPPED = True


def train_dataset():
    bootstrap()
    from lite_dataset import FloorplanDatasetLite
    return FloorplanDatasetLite("./")


def val_dataset():
    bootstrap()
    from lite_dataset_test import FloorplanDatasetLiteTest
    return FloorplanDatasetLiteTest("./")


# --------------------------------------------------------------------------
# sequence pair  <->  geometry
# --------------------------------------------------------------------------
def topo(n, edges):
    """Kahn topological sort; ties broken by block id.  None if cyclic."""
    indeg = [0] * n
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        indeg[b] += 1
    stack = [i for i in range(n - 1, -1, -1) if indeg[i] == 0]
    out = []
    while stack:
        u = stack.pop()
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return out if len(out) == n else None


def hv_from_rects(x, y, w, h, eps=1e-9):
    """Build the strict relation graphs of a legal packing.

    i left of j  <=>  x_i + w_i <= x_j  AND  y-ranges overlap
    i below  j   <=>  y_i + h_i <= y_j  AND  x-ranges overlap

    The overlap requirement is what keeps the union acyclic: diagonal pairs get
    no direct edge, their order is implied through the two permutations instead
    (see docs/07_第二阶段设计.md §10).
    """
    n = len(x)
    H, V = [], []
    x1 = x + w
    y1 = y + h
    for i in range(n):
        for j in range(i + 1, n):
            yov = min(y1[i], y1[j]) - max(y[i], y[j])
            xov = min(x1[i], x1[j]) - max(x[i], x[j])
            if yov > eps:
                if x1[i] <= x[j] + eps:
                    H.append((i, j))
                elif x1[j] <= x[i] + eps:
                    H.append((j, i))
            if xov > eps:
                if y1[i] <= y[j] + eps:
                    V.append((i, j))
                elif y1[j] <= y[i] + eps:
                    V.append((j, i))
    return H, V


def sp_from_rects(x, y, w, h):
    """Consistent sequence pair of a legal packing (None if a cycle appears)."""
    n = len(x)
    H, V = hv_from_rects(x, y, w, h)
    gp = topo(n, H + V)
    gm = topo(n, H + [(b, a) for (a, b) in V])
    if gp is None or gm is None:
        return None
    return gp, gm


# class of the unordered pair (i<j):
#   0 : i left of j     (i<j in both)
#   1 : i below j       (i<j in gp, j<i in gm)
#   2 : j below i       (j<i in gp, i<j in gm)
#   3 : j left of i     (j<i in both)
LEFT, BELOW, ABOVE, RIGHT = 0, 1, 2, 3


def pair_orders(gp, gm, n):
    """Upper-triangle pair table of (i, j, cls, i_before_j_gp, i_before_j_gm)."""
    pp = np.empty(n, dtype=np.int64)
    pm = np.empty(n, dtype=np.int64)
    pp[list(gp)] = np.arange(n)
    pm[list(gm)] = np.arange(n)
    I, J = np.triu_indices(n, 1)
    bp = pp[I] < pp[J]
    bm = pm[I] < pm[J]
    cls = np.where(bp, np.where(bm, LEFT, BELOW), np.where(bm, ABOVE, RIGHT))
    return I, J, cls.astype(np.int64), bp, bm


def class_edges(n, I, J, cls):
    """Turn a per-pair class assignment into the H / V edge lists."""
    H, V = [], []
    for a, b, c in zip(I.tolist(), J.tolist(), cls.tolist()):
        if c == LEFT:
            H.append((a, b))
        elif c == RIGHT:
            H.append((b, a))
        elif c == BELOW:
            V.append((a, b))
        else:
            V.append((b, a))
    return H, V


def bitset_closure(n, edges, order):
    """Transitive closure as bitsets, DP along a topological order."""
    succ = [0] * n
    for a, b in edges:
        succ[a] |= 1 << b
    reach = [0] * n
    for u in reversed(order):
        acc = 0
        s = succ[u]
        while s:
            low = s & -s
            v = low.bit_length() - 1
            acc |= reach[v] | low
            s ^= low
        reach[u] = acc
    return reach


# --------------------------------------------------------------------------
# GT rectangles
# --------------------------------------------------------------------------
def rects_from_fp(fp, n=None):
    """(w, h, x, y) float arrays from a floorset_lite `fp_sol` row."""
    fp = np.asarray(fp, dtype=np.float64)
    if n is None:
        n = int((fp != -1).any(axis=1).sum())
    fp = fp[:n]
    return fp[:, 0].copy(), fp[:, 1].copy(), fp[:, 2].copy(), fp[:, 3].copy()


def rects_from_polys(polys, n=None):
    """(w, h, x, y) float arrays from the validation-set polygon label."""
    if n is None:
        n = len(polys)
    w = np.zeros(n)
    h = np.zeros(n)
    x = np.zeros(n)
    y = np.zeros(n)
    for i in range(n):
        v = np.asarray(polys[i])
        v = v[v[:, 0] != -1]
        x[i] = v[:, 0].min()
        y[i] = v[:, 1].min()
        w[i] = v[:, 0].max() - x[i]
        h[i] = v[:, 1].max() - y[i]
    return w, h, x, y


def block_count(area_target):
    return int((np.asarray(area_target) != -1).sum())


def triu_pairs(n):
    return np.triu_indices(n, 1)
