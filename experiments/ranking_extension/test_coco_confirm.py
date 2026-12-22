"""Tests of fixed headline endpoints using synthetic data, independent of the COCO scores."""
import unittest
from itertools import permutations
import numpy as np
from coco_confirm import joint,bootstrap,recalc


class ConfirmTests(unittest.TestCase):
    def test_grouped_exact(self):
        a=np.array([0,0,1,2,3,9])
        b=np.array([3,4,6,1,0,5])
        for B in [0,2,4,8,16]:
            valid=[]
            gid=B//(a+1)
            for idx in permutations(range(len(a))):
                if np.array_equal(gid[list(idx)],gid):
                    valid.append(np.mean(1/(1+a+b[list(idx)])))
            np.testing.assert_allclose(recalc(a,b,B),[min(valid),max(valid)],rtol=0,atol=1e-12)

    def test_common_bootstrap(self):
        sample=np.random.default_rng(42).random((8,3))
        sample[:,2]=sample[:,0]-sample[:,1]
        rep=bootstrap(sample,123)
        draws=np.random.default_rng(20261220).integers(8,size=(123,8))
        np.testing.assert_allclose(rep,sample[draws].mean(1))
        np.testing.assert_allclose(rep[:,0]-rep[:,1],rep[:,2],rtol=0,atol=1e-12)

    def test_max_studentized(self):
        sample=np.column_stack([np.arange(12),np.arange(12)**2,np.ones(12)])
        rep=bootstrap(sample,2000)
        est=sample.mean(0)
        lo,hi,q=joint(est,rep)
        self.assertEqual((lo[-1],hi[-1]),(1.,1.))
        u,v=rep[:,:2].std(0,ddof=1)
        ordered=sorted(max(abs(x-est[0])/u,abs(y-est[1])/v) for x,y,_ in rep)
        self.assertAlmostEqual(q,ordered[1900])
        self.assertAlmostEqual(lo[0],est[0]-q*u)
        self.assertAlmostEqual(hi[1],est[1]+q*v)

if __name__=='__main__':
    unittest.main()
