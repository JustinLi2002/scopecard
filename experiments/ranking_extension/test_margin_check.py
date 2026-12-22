"""Checks of the post hoc comparison, including an exact rational construction."""
from fractions import Fraction as F
from itertools import combinations_with_replacement,permutations,product
from unittest import TestCase
from margin_check import fit,compare,threshold,rank,EPS,read_fit


class MarginTests(TestCase):
    def test_small_margins(self):
        for ties in (False, True):
            seq=list(combinations_with_replacement(range(5),3))
            for x,y in product(seq,repeat=2):
                d,lo,hi,w0,w1=fit([(x,y)],ties)
                exact={float(sum(F(1,rank(a+b,ties)) for a,b in zip(x,perm))/3)
                       for perm in permutations(y)}
                self.assertLessEqual(lo,min(exact)+EPS)
                self.assertGreaterEqual(hi,max(exact)-EPS)
                for w in (w0,w1):
                    self.assertTrue(any(abs(w-t)<EPS for t in exact))
                if not ties:
                    self.assertAlmostEqual(lo,min(exact))
                    self.assertAlmostEqual(hi,max(exact))

    def test_every_merged_rank_pair(self):
        for r in range(1,25):
            for s in range(r+1,26):
                for D in (1,2,4,10,4000):
                    g=lambda t: F(1,t)-F(1,t+D)
                    d=(F(1,r)-F(1,s))/2
                    e=min((g(r)-g(s))/(4*g(r)),d/(2*g(r)))
                    p=F(1,2)-e
                    self.assertTrue(0<p<F(1,2))
                    # B loses g(s)/2 or g(r)/2. A loses p*g(r) in both worlds.
                    lo=d-p*g(r)+g(s)/2
                    hi=d-p*g(r)+g(r)/2
                    self.assertTrue(0<lo<d<hi)
                    self.assertEqual(hi-lo,(g(r)-g(s))/2)

    def test_explicit_eight_queries(self):
        a=fit([([2]*8,[0]*5+[1]*3)],False)
        b=fit([([2]*4+[3]*4,[0]*4+[1]*4)],False)
        for x,y,sgn in [(a,b,1),(b,a,-1)]:
            c=compare(x,y)
            self.assertEqual(c['sign'],sgn)
            self.assertAlmostEqual(c['retained'],1/24)
            self.assertAlmostEqual(c['low'],17/480)
            self.assertAlmostEqual(c['high'],25/480)
            self.assertEqual((c['preserved'],c['direction'],c['both']),(1,0,1))

    def test_endpoints(self):
        self.assertEqual(threshold(.1,.2,.1),'open')
        self.assertEqual(threshold(.1,.2,.2),'open')
        self.assertEqual(threshold(.1,.2,0),'above')
        self.assertEqual(threshold(.1,.2,.3),'below')
        self.assertEqual(threshold(.1,.2,.1-1e-14),'open')
        with self.assertRaises(ValueError):
            compare((1,)*5,(1,)*5)
        with self.assertRaises(ValueError):
            read_fit({},'wn',8,16)

    def test_outer_interval_alone_does_not_prove_ambiguity(self):
        out=compare((.6,.3,.6,.41,.42),(.5,.1,.3,.2,.21))
        self.assertEqual(out['both'],0)
        self.assertEqual(out['direction'],0)
