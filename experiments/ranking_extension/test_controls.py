import unittest
from itertools import combinations, product
import numpy as np
from ablation import bins_required
from controls import cdf, wn_hit, rr_no_ties, wn_mrr, pos_order


class ControlChecks(unittest.TestCase):
    def test_uniform_with_ties(self):
        specs=[]; target=[]
        for N in range(2,9):
            for size in range(1,N):
                for a in range(N+1):
                    for t in range(N-a+1):
                        specs.append([N,a,t,size])
                        twice=[2]*a+[1]*t+[0]*(N-a-t)
                        target.append([1+(sum(c)+1)//2 for c in combinations(twice,size)])
        n,a,t,b=np.array(specs).T
        for k in [1,2,3,10]:
            exact=[np.mean(np.array(v)<=k) for v in target]
            np.testing.assert_allclose(wn_hit(n,a,t,b,k),exact,atol=1e-12,rtol=0)
        exact=np.array([np.mean(1./np.array(v)) for v in target])
        np.testing.assert_allclose(rr_no_ties(n[t==0],a[t==0],b[t==0]),exact[t==0],atol=1e-12)
        mu,err=wn_mrr(n,a,t,b,243)
        self.assertLess(abs(mu-exact.mean()),6*err+1e-10)

    def test_multi_positive(self):
        n=np.array([6,6,6])
        q=np.zeros(3,int)
        rank=pos_order(q,np.array([1.,4.,4.]),np.array([0,2,1]))
        self.assertListEqual(rank.tolist(),[2,1,0])
        outrank=np.array([4,2,0])
        for k,m in product(range(1,6),range(1,6)):
            probs=cdf(n,outrank,m,k-1-rank)
            brute=[np.mean([sum(i<r for i in take)+j<k for r,j in zip(outrank,rank)])
                   for take in combinations(range(6),m)]
            self.assertAlmostEqual(np.mean(probs),np.mean(brute))

    def test_minimax_buckets(self):
        for cap,eps in product([1,2,10],[0,.01,.05,.1,.22,.4]):
            need=bins_required(8,cap,eps)
            g=lambda r: 1/r-1/(r+cap)
            possible=[]
            for cuts in product(range(2),repeat=7):
                starts=[1]+[i+2 for i,c in enumerate(cuts) if c]+[9]
                if all(g(u)-g(v-1)<=2*eps+1e-15 for u,v in zip(starts,starts[1:])):
                    possible.append(len(starts)-1)
            self.assertEqual(min(possible),len(need))

    def test_diameter(self):
        for lo,hi,c in product(range(1,7),range(1,7),range(1,6)):
            if lo>=hi: continue
            high=.5*(1/lo+1/(hi+c))
            low=.5*(1/hi+1/(lo+c))
            self.assertAlmostEqual(high-low,.5*((1/lo-1/(lo+c))-(1/hi-1/(hi+c))))


if __name__ == '__main__':
    unittest.main()
