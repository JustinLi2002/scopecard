"""Exhaustive checks with independent enumeration, including archive-style ties."""
import unittest
from itertools import product, combinations_with_replacement as cwr, permutations
from fractions import Fraction
import numpy as np
from bounds import bounds, totals, change_budget


class BoundsTest(unittest.TestCase):
    def test_characterization(self):
        # Enumerate rectangle equalities for every integer-valued score in this grid.
        for f in product(range(-2, 3), repeat=5):
            invariant = all(f[i+j]+f[u+v] == f[i+v]+f[u+j] for i,u in cwr(range(3),2)
                            for j,v in cwr(range(3),2))
            self.assertEqual(invariant, len(set(np.diff(f))) == 1)

    def test_extrema(self):
        # Every pair of marginal histograms for n = 3, 0..4 half-score units.
        for a,b in product(cwr(range(5),3), repeat=2):
            x,y = np.array(a), np.array(b)
            parity = x % 2
            keys = [np.full(3,2)]
            ps = list(permutations(range(3)))
            ranks = np.array([[1+(a[i]+b[j]+1)//2 for i,j in enumerate(p)] for p in ps])
            compatible = [all(parity[i] == parity[j] for i,j in enumerate(p)) for p in ps]
            for k in (None, 1, 2, 3):
                vs = ((1./ranks) if k is None else ranks<=k).mean(axis=1)
                lo, hi = totals(x,y,keys,k)
                self.assertLessEqual(lo, vs.min()+1e-12)
                self.assertGreaterEqual(hi, vs.max()-1e-12)
                if k is not None or (all(parity==0) and all(y%2==0)):
                    self.assertAlmostEqual(lo, vs.min())
                    self.assertAlmostEqual(hi, vs.max())
                low, high = totals(x,y,keys+[parity],k,parity=True)
                self.assertAlmostEqual(low,vs[compatible].min())
                self.assertAlmostEqual(high,vs[compatible].max())

    def test_rounding_failure(self):
        # Same-order sorting need not maximize MRR for rounded ties.
        x,y = np.array([0,1]), np.array([1,2])
        rr = lambda z: (1./(1+(z+1)//2)).mean()
        self.assertLess(rr(x+y), rr(x+y[::-1]))

    def test_nesting(self):
        r = np.random.default_rng(0)
        for _ in range(15):
            n = r.integers(1,8,85)
            x, y = r.integers(0,30,len(n)), r.integers(0,2*n+1)
            for k in (1,2,10,None):
                bounds(x,y,n,k)

    def test_budget(self):
        for r in product(range(1,4), repeat=3):
            for c in product(range(3), repeat=3):
                for k in (None, 2):
                    score = lambda t: Fraction(1,t) if k is None else int(t<=k)
                    choices = [(sum(score(u)-score(u+v) for u,v in zip(r,b)), sum(b))
                               for b in product(*(range(h+1) for h in c))]
                    for goal in (Fraction(1,4), Fraction(1,2), 1, 2):
                        want = min((cost for loss,cost in choices if loss>=goal),default=None)
                        self.assertEqual(change_budget(r,c,goal,k), want)


if __name__ == '__main__':
    unittest.main()
