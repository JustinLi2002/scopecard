"""The conditions for the E1 and E2 runs (GOWALLA_EXPANSION_DESIGN.md, Sections 4 and 5). Exit status 0 only if all hold.

  1. SimpleX and BSPM-EM, trained on the full release training file, reach a test Recall@20 within 0.003 of the
     published value.
  2. At the measured speed, 100 epochs of SimpleX on the target, the most a run can take, need at most 72 hours.

usage: python -I gatecheck.py --runs RUNS --timing DIR
"""
import argparse
import json
import os
import sys

PUBLISHED = {'simplex': (0.1872, 0.1557), 'bspm': (0.1920, 0.1597)}
GATE, HOURS, EPOCHS = 0.003, 72, 100


def read(*path):
    with open(os.path.join(*path), encoding='utf-8') as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--timing', required=True)
    a = ap.parse_args(argv)
    good = True
    for m, (recall, ndcg) in PUBLISHED.items():
        try:
            g = read(a.runs, 'gate', m + '_s0', 'meta.json')
        except FileNotFoundError:
            print('gate %s: no result  FAILED' % m)
            good = False
            continue
        gap = g['gate_recall20'] - recall
        fine = abs(gap) <= GATE + 1e-12
        print('gate %s: Recall@20 %.4f, published %.4f, difference %+.4f; NDCG@20 %.4f, published %.4f; %.0f s  %s' % (
            m, g['gate_recall20'], recall, gap, g['gate_ndcg20'], ndcg, g.get('train_seconds', g.get('seconds')), 'ok' if fine else 'FAILED'))
        good &= fine
    for kind in ('gate', 'E2'):
        t = read(a.timing, kind, 'timing.json')
        hours = t['epoch_seconds'] * EPOCHS / 3600
        fine = kind == 'gate' or hours <= HOURS
        print('time %s: %.1f ms a batch, %.0f s an epoch, %d epochs %.1f h, %.1f GiB on %s  %s' % (
            kind, 1e3 * t['batch_seconds'], t['epoch_seconds'], EPOCHS, hours, t['peak_gpu_gib'] or 0, t['device'], 'ok' if fine else 'FAILED'))
        good &= fine
    print('GATE_OK' if good else 'GATE_FAILED')
    sys.exit(0 if good else 1)


if __name__ == '__main__':
    main()
