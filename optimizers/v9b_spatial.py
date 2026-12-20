"""v9b: order cluster units spatially and put boundary partners beside them."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v9a_rerank as rerank


class SpatialOptimizer(rerank.V9Optimizer):
    keep_contact = True

    def __init__(self, verbose=False):
        # Minimum raw box supplies a reference scale. Compute wirelength only
        # once per candidate, after the edge adjustments and overlap repair.
        super().__init__(verbose=verbose, lam=0.)

    @staticmethod
    def row_order(members, centers, bnd, clu, mib):
        # Each cluster stays together, and its leftmost / rightmost member
        # can occupy the end of this row. MIB means shape, not adjacency.
        items = sorted(members, key=lambda i: centers[i])
        l = next((i for i in items if bnd[i] & 1), None)
        r = next((i for i in reversed(items) if i != l and bnd[i] & 2), None)
        units = {}
        for i in items:
            key = int(clu[i]) if clu[i] > 0 else -1-int(i)
            units.setdefault(key, []).append(i)

        def position(ids):
            if l in ids:
                return -float('inf')
            if r in ids:
                return float('inf')
            return sum(centers[i] for i in ids) / len(ids)
        inner = [i for ids in sorted(units.values(), key=position)
                 for i in ids if i != l and i != r]
        return ([] if l is None else [l]) + inner + ([] if r is None else [r])
