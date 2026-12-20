"""Small regression tests. Run from the project root next to FloorSet/."""
import unittest
import numpy as np
import run_eval  # sets official import paths
from optimizers.v9c_shared import SharedOptimizer, spatial

class GeometryTests(unittest.TestCase):
    def test_edge_corner_shape_boundary(self):
        # A-B share an edge, B-C only touch at a corner. A misses two
        # requested sides of the same corner, which is a single violation.
        pos = np.array([[[0.,0.,1.,1.], [1.,0.,1.,1.], [2.,1.,2.,.5]]])
        cons = np.array([[0,0,1,1,6],[0,0,1,1,0],[0,0,1,1,0]])
        area, b, g, m, n = spatial.rerank.violations(*pos.transpose(2,0,1),cons)
        self.assertEqual((b[0],g[0],m[0],n), (1,1,1,5))

    def test_locked_mib(self):
        grp = np.array([1,1,2,2])
        fixed = np.array([True,False,True,False])
        pre = np.zeros(4,dtype=bool)
        w = np.array([2., 1., 1., 2.])
        h = np.array([3., 6., 1., 3.])
        remaining = SharedOptimizer.share_shapes(grp, fixed, pre, w, h, w*h)
        self.assertEqual(remaining.tolist(), [0,0,2,2])
        self.assertEqual(w.tolist(), [2.,2.,1.,2.])
        self.assertEqual(h.tolist(), [3.,3.,1.,3.])
        self.assertEqual(fixed.tolist(), [True,True,True,False])

    def test_one_colliding_candidate(self):
        a = np.array([[0.,1.],[0.,.5]])
        hit = spatial.rerank.overlaps(a, np.zeros_like(a), np.ones_like(a), np.ones_like(a))
        self.assertEqual(hit.tolist(), [False, True])

if __name__ == '__main__':
    unittest.main()
