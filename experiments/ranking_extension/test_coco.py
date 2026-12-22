"""Offline. No pretrained weights, real images or network."""
import io, json, tarfile, tempfile, unittest
from itertools import combinations
from pathlib import Path
import numpy as np
from coco import parse_shard, scores, unit


class CocoChecks(unittest.TestCase):
    def test_case_policy(self):
        from coco import caption_inputs
        original=['A DOG, USA.  ', 'lowercase', 'JPEG-2']
        self.assertEqual(caption_inputs(original,'siglip2'), ['a dog, usa.  ', 'lowercase', 'jpeg-2'])
        for model in ['clip','openclip','qwen']:
            self.assertEqual(caption_inputs(original,model),['A DOG, USA.  ', 'lowercase', 'JPEG-2'])

    def test_archive_index(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'test.tar'
            with tarfile.open(p,'w') as f:
                for ext,buf in [('json',json.dumps({'cocoid':42,'captions':['a']*5}).encode()),
                                ('jpg',b'fixture')]:
                    entry=tarfile.TarInfo('001.'+ext)
                    entry.size=len(buf)
                    f.addfile(entry,io.BytesIO(buf))
            [(uid,caps,(start,n))]=list(parse_shard(p))
            self.assertEqual(uid,42)
            self.assertEqual(caps,['a']*5)
            self.assertEqual(p.read_bytes()[start:start+n],b'fixture')

    def test_rank_and_size(self):
        rng=np.random.default_rng(1)
        x=unit(rng.normal(size=(12,8)))
        x[2]=x[0]
        y=unit(rng.normal(size=(60,8)))
        fold=np.repeat(np.arange(3),4)
        ids=rng.permutation(12)
        a,b,v=scores(x,y,fold,ids,block=7)
        for row,z in enumerate(y @ x.T):
            p=row//5
            order=np.lexsort((ids,-z))
            above=order[:list(order).index(p)]
            self.assertEqual(a[row],np.count_nonzero(fold[above]==fold[p]))
            self.assertEqual(a[row]+b[row],len(above))
            sample=np.array([sum(j in above for j in s) for s in combinations(set(range(12))-{p},3)])
            self.assertAlmostEqual(v['MRR'][2][row],np.mean(1./(1+sample)))
            self.assertAlmostEqual(v['R1'][2][row],np.mean(sample==0))
            self.assertAlmostEqual(v['AUC'][2][row],np.mean(1-sample/3))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            unit([[0,0]])
        with self.assertRaises(ValueError):
            scores(np.ones((4,2)),np.ones((20,2)),np.array([0,0,0,1]),np.arange(4))


if __name__=='__main__':
    unittest.main()
