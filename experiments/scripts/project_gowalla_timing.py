"""Go criterion 4 of the Gowalla measured-c design (Section 15): do the measured end-to-end
timings let tier 1 or tier 2 finish by the deadline, with every job at the 1,000-epoch cap?

Reads the timing.json files written by the HPC timing job:
  <timing dir>/train_<E1|E2>_K<0|2|3>/timing.json    epoch, evaluation and setup seconds
  <timing dir>/score_<E1|E2>_<popularity|random>/timing.json    scoring seconds, projected to all queries
One training job = setup + cap x epoch + (cap / 10) x validation pass + (cap / 20) x saving
+ scoring (setup + all queries, as measured for the untrained K = 3 model). The slower of the two
timed epochs is used. Saving is not measured: --save-seconds is an allowance per 20 epochs for one
resumable state (about 1.1 GB in E2) and up to two best checkpoints (about 0.36 GB each).
Jobs go to --gpus GPUs, longest first, each to the GPU that is free first. Queue waits are not
modelled except through --queue-hours, added once. No training result is read.

The projection holds for the GPU type the timing job ran on, which is printed.

usage: python -I project_gowalla_timing.py <timing dir> [--gpus 2,4,6,8] [--start 2026-12-20]
         [--deadline 2027-01-03] [--save-seconds 10] [--queue-hours 0] [--wall-hours 24]
"""
import argparse
import datetime as dt
import heapq
import json
import math
import os

KS = (0, 2, 3)
NAMES = {0: 'MF', 2: 'K = 2', 3: 'K = 3'}
E1_SEEDS, TIER_SEEDS = 5, {1: 5, 2: 3}
CAP, EVAL_EVERY, SAVE_EVERY = 1000, 10, 20                # design Section 6; train_gowalla.py


def read(d, name):
    with open(os.path.join(d, name, 'timing.json'), encoding='utf-8') as f:
        return json.load(f)


def train_seconds(t, save):
    return (t['setup_seconds'] + CAP * max(t['epoch_seconds']) + CAP // EVAL_EVERY * t['eval_pass_seconds']
            + CAP // SAVE_EVERY * save)


def score_seconds(t):
    return t['setup_seconds'] + t['projected_seconds_all_queries']


def job_hours(d, save):
    """{(kind, K or 'popularity'): hours of one job}."""
    h = {}
    for kind in ('E1', 'E2'):
        learned = score_seconds(read(d, 'score_%s_random' % kind))
        for K in KS:
            h[(kind, K)] = (train_seconds(read(d, 'train_%s_K%d' % (kind, K)), save) + learned) / 3600
        h[(kind, 'popularity')] = score_seconds(read(d, 'score_%s_popularity' % kind)) / 3600
    return h


def tier_jobs(h, tier):
    out = [h[('E1', 'popularity')], h[('E2', 'popularity')]]
    for K in KS:
        out += [h[('E1', K)]] * E1_SEEDS + [h[('E2', K)]] * TIER_SEEDS[tier]
    return out


def makespan(jobs, gpus):
    """Longest job first, each to the GPU that is free first."""
    load = [0.0] * gpus
    for j in sorted(jobs, reverse=True):
        heapq.heappush(load, heapq.heappop(load) + j)
    return max(load)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('timing')
    ap.add_argument('--gpus', default='1,2,4,6,8')
    ap.add_argument('--start', default='2026-12-20')
    ap.add_argument('--deadline', default='2027-01-03')
    ap.add_argument('--save-seconds', type=float, default=10.0)
    ap.add_argument('--queue-hours', type=float, default=0.0)
    ap.add_argument('--wall-hours', type=float, default=24.0)
    a = ap.parse_args(argv)
    day = lambda s: dt.datetime.combine(dt.date.fromisoformat(s), dt.time())
    start, deadline = day(a.start), day(a.deadline)
    window = (deadline - start).total_seconds() / 3600

    print('| measured | GPU | epoch s | validation pass s | setup s | peak GPU GiB |')
    print('|---|---|---|---|---|---|')
    for kind in ('E1', 'E2'):
        for K in KS:
            t = read(a.timing, 'train_%s_K%d' % (kind, K))
            print('| %s %s | %s | %s | %.1f | %.1f | %.1f |' % (
                kind, NAMES[K], t['device'], ', '.join('%.1f' % s for s in t['epoch_seconds']),
                t['eval_pass_seconds'], t['setup_seconds'], t['peak_gpu_gib']))
    print()
    print('| scoring, all queries | GPU | seconds | setup s | peak GPU GiB |')
    print('|---|---|---|---|---|')
    for kind in ('E1', 'E2'):
        for m in ('popularity', 'random'):
            t = read(a.timing, 'score_%s_%s' % (kind, m))
            print('| %s %s | %s | %.0f | %.1f | %.1f |' % (kind, 'popularity' if m == 'popularity' else 'untrained K = 3',
                                                          t['device'], t['projected_seconds_all_queries'], t['setup_seconds'],
                                                          t['peak_gpu_gib']))
    h = job_hours(a.timing, a.save_seconds)
    print()
    print('One job at the %d-epoch cap, hours (wall-time segments of %g h): %s' % (CAP, a.wall_hours, '; '.join(
        '%s %s %.1f (%d)' % (k, NAMES[K], h[(k, K)], math.ceil(h[(k, K)] / a.wall_hours)) for k in ('E1', 'E2') for K in KS)))
    print()
    print('Window %s to %s: %.0f h. Saving: an allowance of %g s per 20 epochs (not measured); queue allowance %g h.' % (
        a.start, a.deadline, window, a.save_seconds, a.queue_hours))
    print()
    print('| tier | GPU-hours | GPUs | hours to finish | done by | fits |')
    print('|---|---|---|---|---|---|')
    fits = {}
    for tier in (1, 2):
        jobs = tier_jobs(h, tier)
        for g in (int(x) for x in a.gpus.split(',')):
            m = makespan(jobs, g) + a.queue_hours
            fits[(tier, g)] = m <= window
            print('| %d | %.0f | %d | %.0f | %s | %s |' % (tier, sum(jobs), g, m, (start + dt.timedelta(hours=m)).strftime('%m/%d %H:%M'),
                                                         'yes' if fits[(tier, g)] else 'no'))
    return h, fits


if __name__ == '__main__':
    main()
