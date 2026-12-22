"""Offline regression tests. Only synthetic training metadata and paired quantities."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gowalla_sensitivity as T


def example(c, k, s):
    lr, reg = T.GRID[c]
    level = .2 if (k == 3 and c == 'lr_half') or (k == 2 and c == 'l2_double') else .1
    return dict(config=dict(T.A.CONFIG, lr=lr, regs=reg), kind='E2', K=k, seed=s, numpy='1.26.4',
                torch='2.4.0+cu124', train_pairs=3683081, n_users=107092, n_items=1280969,
                batches_per_epoch=1799, code_sha256=T.code('train'), target_files_sha256=T.TARGET,
                best_valid_recall20=level, best_epoch=10, stopped='early_stopping', epochs_run=60,
                best_sha256='d'*64, history=[[10*i, level, .07, 1., 1., 0.] for i in range(1,7)])


class Checks(unittest.TestCase):
    def test_validation_only_and_lock(self):
        with tempfile.TemporaryDirectory() as name:
            args = SimpleNamespace(out=Path(name), base=Path(name)/'defaults')
            for t in itertools.product(T.GRID, T.DEPTHS, T.SCREEN):
                d = T.path(args, *t)
                d.mkdir(parents=True)
                (d/'meta.json').write_text(json.dumps(example(*t)), encoding='utf-8')
            self.assertEqual(T.selection(args, True), {'2':'l2_double', '3':'lr_half'})
            self.assertEqual(T.selection(args), {'2':'l2_double', '3':'lr_half'})
            f = T.path(args, 'base', 2, 0)/'meta.json'
            f.write_text(f.read_text()+' ', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'lock'):
                T.selection(args, True)

    def test_incomplete_nonfinite_and_tie(self):
        s = {t:.1 for t in itertools.product(T.GRID, T.DEPTHS, T.SCREEN)}
        self.assertEqual(T.choose(s)['selected'], {'2':'base','3':'base'})
        s['lr_double', 2, 1] = float('nan')
        with self.assertRaises(ValueError):
            T.choose(s)
        del s['lr_double', 2, 1]
        with self.assertRaises(ValueError):
            T.choose(s)

    def test_provenance(self):
        t = ('lr_half',3,0)
        for field, val in [('K',2), ('seed',1), ('kind','E1'), ('config', T.A.CONFIG),
                           ('target_files_sha256',''), ('code_sha256',{}), ('best_epoch',20),
                           ('epochs_run',50), ('stopped','max_epochs'), ('best_valid_recall20',.25)]:
            m = example(*t)
            m[field] = val
            with self.assertRaises(ValueError):
                T.validate(m, *t)
        m = example(*t)
        m.update(history=[[i*10,i/1000] for i in range(1,101)], best_epoch=1000, best_valid_recall20=.1,
                 stopped='max_epochs', epochs_run=1000)
        self.assertEqual(T.validate(m,*t), .1)

    def test_jobs_and_reuse(self):
        for c2,c3 in itertools.product(('base','l2_half'), ('base','lr_half')):
            picked = {'2':c2, '3':c3}
            with patch.object(T, 'selection',return_value=picked), patch.object(T,'fit') as fit, \
                    patch.object(T,'score') as score:
                for i in range(8):
                    T.follow(None, i)
                added = {(picked[str(k)], k, s) for k,s in itertools.product(T.DEPTHS,T.CHECK)
                         if picked[str(k)] != 'base'}
                self.assertCountEqual([c.args[1] for c in fit.call_args_list], added)
                self.assertCountEqual([c.args[1] for c in score.call_args_list], set(T.TRIALS)|added)
                required = {(cfg[str(k)], k, s) for _,cfg,_,seeds in T.scenarios(picked,False)
                            for k,s in itertools.product(T.DEPTHS,seeds) if cfg[str(k)] != 'base'}
                self.assertEqual(required, set(T.TRIALS)|added)

    def test_derived_pairing(self):
        o = np.array([-.2, -.3, .3])
        c = np.array([-.1, .1, -.2])
        inputs = dict(delta_O=o,delta_target=c,W=np.ones(3)*.5,delta_U=2*c-o,Wc=o-c,
                      delta_ndcg_O=o,delta_ndcg_C=c,delta_recall_O=o,delta_recall_C=c)
        v = T.derive(inputs)
        np.testing.assert_allclose(v['auc_absolute_change'], [-.1,-.2,-.1])
        np.testing.assert_allclose(v['recall_shift'], [.1,.4,-.5])
        np.testing.assert_allclose(v['margin'], [-.2,.2,.4])
        self.assertTrue(set(T.DIFF) <= v.keys())


if __name__ == '__main__':
    unittest.main()
