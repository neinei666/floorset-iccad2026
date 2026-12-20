"""Row-level search after v9c. Build row_search.cpp with build_rows.py first."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v9c_shared as v9
from v9a_rerank import overlaps, violations

def _load(symbol="search_rows"):
    suffix = '.dll' if sys.platform=='win32' else '.dylib' if sys.platform=='darwin' else '.so'
    path = HERE / ('row_search' + suffix)
    if not path.is_file():
        raise FileNotFoundError("Run python build_rows.py before using row search")
    lib = ct.CDLL(str(path))
    func = getattr(lib, symbol)
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    idx = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    num = ct.c_int
    func.argtypes = [num,num,num,ptr,idx,num,ptr,num,ptr,num,ptr,ptr]
    func.restype = num
    return func


class RowSearchOptimizer(v9.SharedOptimizer):
    capture = True
    steps = 11000
    symbol = "search_rows"

    def __init__(self, verbose=False):
        super().__init__(verbose)
        self.search = _load(self.symbol)

    def select_pool(self, pool, area, cons, wl, hl, pre_xy, top, bnet, pnet):
        result = super().select_pool(pool, area, cons, wl, hl, pre_xy, top, bnet, pnet)
        if result is not None:
            self.rows = pool[self.last_pool['chosen']][1]
            self.last_pool = None
        return result

    def solve(self, block_count, area_targets, b2b_connectivity, p2b_connectivity,
              pins_pos, constraints, target_positions=None):
        self.rows = None
        orig = super().solve(block_count, area_targets, b2b_connectivity, p2b_connectivity,
                             pins_pos, constraints, target_positions)
        if not self.rows:
            return orig
        n = block_count
        cons = np.asarray(constraints[:n])
        area = np.asarray(area_targets[:n], dtype=np.float64)
        old = np.asarray(orig, dtype=np.float64)
        data = np.ascontiguousarray(np.column_stack((area,cons[:,:5],old)))
        rows = np.asarray([i for r in self.rows for i in [len(r),*r]],dtype=np.int32)
        if data.shape != (n, 10) or not np.isfinite(data).all():
            return orig
        def matrix(a, cols):
            if a is None or len(a)==0:
                return np.empty((0, cols))
            arr = np.asarray(a)
            if arr.ndim != 2 or arr.shape[1] < cols:
                raise ValueError("Incomplete net or terminal coordinates")
            return np.ascontiguousarray(arr[:,:cols], dtype=np.float64)
        b = matrix(b2b_connectivity,3)
        p = matrix(p2b_connectivity,3)
        t = matrix(pins_pos,2)
        out = np.empty_like(old)
        ok = self.search(n, len(self.rows), self.steps, data, rows, len(b), b,
                         len(p), p, len(t), t, out)
        if not ok or not np.isfinite(out).all() or (out[:,:2]<0).any() or (out[:,2:]<=0).any():
            return orig
        lock = (cons[:,0]!=0) | (cons[:,1]!=0)
        pre = cons[:,1]!=0
        if (not np.array_equal(out[pre],old[pre]) or not np.array_equal(out[lock,2:],old[lock,2:])
                or (np.abs(out[:,2]*out[:,3]-area)[~lock]>.01*area[~lock]).any()
                or overlaps(*out.T[:,None,:]).any()):
            return orig
        # The search treats compatible shared shapes as one variable.
        # Reject a change if any new MIB shape appeared after rounding.
        if violations(*out.T[:,None,:],cons)[3][0] > violations(*old.T[:,None,:],cons)[3][0]:
            return orig
        return out.tolist()
