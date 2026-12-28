"""Train SimpleX on Gowalla (GOWALLA_EXPANSION_DESIGN.md): the reproduction gate, E1 or E2.

  gate  release space, the release's full training file. The official run evaluates on the test file after every
        epoch and stops on it; this protocol is used here only, to compare with the published values. No
        estimand uses the gate's checkpoint.
  E1    release space, trained on bench_train.
  E2    target space, trained on bench_train + extra.
        E1 and E2 evaluate on bench_valid over O, the user's training locations masked.
Official rules (configuration SimpleX_gowalla_m1, RecBox 0.0.4): NDCG@20 after every epoch. If it is not at least
the best value + 1e-6, the learning rate drops to a tenth (at least 1e-6) and the best weights are loaded again;
three such epochs in a row stop the run, 100 epochs at most. The best weights are the result.
One epoch visits every training pair once in random order, the last short batch included. The random numbers of
an epoch depend on (seed, epoch) only, so a resumed run draws the same batches.
Resumable: state.pt every five epochs; the same command goes on from there.
--time-batches N: timing only. N batches and one evaluation; writes timing.json with seconds and memory, no metric.

usage: python -I train_simplex.py --target DIR --kind gate|E1|E2 --seed S --out DIR [--time-batches N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'scripts')]
import gowalla_common as G  # noqa: E402
import gowalla_torch as GT  # noqa: E402
import more_models as M  # noqa: E402

DESIGN = 'GOWALLA_EXPANSION_DESIGN.md'
SAVE_EVERY = 5


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def atomic_save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def generator(seed, epoch, dev):
    """The random numbers of one epoch: order of the pairs, negatives, dropout."""
    s = int(np.random.SeedSequence([int(seed), int(epoch), 29]).generate_state(1, np.uint64)[0] >> np.uint64(1))
    return torch.Generator(device=dev).manual_seed(s)


def batches(train_u, train_i, n_items, cfg, seed, epoch, dtype=torch.float32):
    """(users, positives, negatives, dropout mask) of every batch of one epoch, on the device of train_u."""
    dev, g = train_u.device, generator(seed, epoch, train_u.device)
    order, keep = torch.randperm(len(train_u), generator=g, device=dev), 1 - cfg['net_dropout']
    for a in range(0, len(order), cfg['batch_size']):
        k = order[a:a + cfg['batch_size']]
        neg = torch.randint(0, n_items, (len(k), cfg['num_negs']), generator=g, device=dev)
        mask = (torch.rand((len(k), cfg['embed_size']), generator=g, device=dev) < keep).to(dtype) / keep
        yield train_u[k], train_i[k], neg, mask


def after_epoch(st, epoch, ndcg, cfg):
    """RecBox's rule after every epoch, on the state st; True if these are the best weights so far. If not,
    the caller loads the best weights again and goes on with the smaller learning rate st['lr']."""
    st['epoch'], better = epoch, ndcg >= st['best'] + cfg['min_delta']
    if better:
        st['best'], st['best_epoch'], st['bad'] = ndcg, epoch, 0
    else:
        st['bad'], st['lr'] = st['bad'] + 1, max(st['lr'] * cfg['lr_factor'], cfg['min_lr'])
        if st['bad'] >= cfg['patience']:
            st['stopped'] = 'early_stopping'
    if st['stopped'] is None and epoch >= cfg['max_epochs']:
        st['stopped'] = 'max_epochs'
    return better


def new_state(cfg):
    return {'epoch': 0, 'best': float('-inf'), 'best_epoch': None, 'bad': 0, 'lr': cfg['lr'], 'stopped': None,
            'train_seconds': 0.0, 'hist': []}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--kind', required=True, choices=['gate', 'E1', 'E2'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--eval-block', type=int, default=2048)
    ap.add_argument('--time-batches', type=int, default=0)
    ap.add_argument('--set', default='{}', help='tests only: changed settings, as JSON')
    ap.add_argument('--stop-after', type=int, default=0, help='tests only: exit after this epoch, as a killed job would')
    a = ap.parse_args(argv)
    GT.setup_torch()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    cfg = dict(M.SIMPLEX, **json.loads(a.set))
    t0 = time.perf_counter()
    T = G.load_target(a.target)
    S = G.build_space(T, a.kind)
    gate = a.kind == 'gate'
    indptr, indices = G.csr(S['train_u'], S['train_i'], S['n_users'])
    if np.diff(indptr).min() < 1:
        raise SystemExit('a user without a training pair')
    model = M.SimpleX(S['n_users'], S['n_items'], indptr, indices, a.seed, dev, cfg)
    opt = torch.optim.Adam(list(model.P.values()), lr=cfg['lr'], fused=dev.type == 'cuda')
    train_u, train_i = torch.from_numpy(S['train_u']).to(dev), torch.from_numpy(S['train_i']).to(dev)
    view, col_of = S['o_items'], None
    if a.kind == 'E2':
        col_of = np.full(S['n_items'], -1, dtype=np.int64)
        col_of[view] = np.arange(len(view))
    key = torch.from_numpy(G.tie_key(T['n_locs'])[S['item_loc'][view]]).to(dev)
    q_user, view = torch.from_numpy(S['q_user']).to(dev), torch.from_numpy(view).to(dev)
    n_batch = -(-len(train_u) // cfg['batch_size'])

    def evaluate():
        return GT.evaluate_topk(*model.ranking_vectors(q_user, view), key, S['test' if gate else 'valid'], S['train_known'],
                                col_of, dev, block=a.eval_block)

    def step(batch):
        loss = model.loss_and_grads(*batch)
        model.clip()
        opt.step()
        return loss

    info = {'design': DESIGN, 'model': 'simplex', 'kind': a.kind, 'seed': a.seed, 'config': cfg,
            'n_users': S['n_users'], 'n_items': S['n_items'], 'train_pairs': len(train_u), 'batches_per_epoch': n_batch,
            'longest_history': model.max_len, 'parameters': model.n_parameters(), 'target_files_sha256': T['files_sha256'],
            'code_sha256': G.sha256_files([os.path.abspath(__file__), M.__file__, GT.__file__, G.__file__]),
            'torch': torch.__version__, 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}

    if a.time_batches:
        it, warm = batches(train_u, train_i, S['n_items'], cfg, a.seed, 1), 20
        for _ in range(warm):
            step(next(it))
        sync(dev)
        t1 = time.perf_counter()
        for _ in range(a.time_batches):
            step(next(it))
        sync(dev)
        t2 = time.perf_counter()
        evaluate()
        sync(dev)
        t3 = time.perf_counter()
        info.update(timing_only=True, setup_seconds=t1 - t0, batch_seconds=(t2 - t1) / a.time_batches, eval_seconds=t3 - t2,
                    epoch_seconds=(t2 - t1) / a.time_batches * n_batch + t3 - t2,
                    peak_gpu_gib=torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else None)
        G.write_json(os.path.join(a.out, 'timing.json'), info)
        print('timing %s on %s: %.1f ms a batch, %d batches, %.0f s an epoch, peak memory %s GiB' % (
            a.kind, info['device'], 1e3 * info['batch_seconds'], n_batch, info['epoch_seconds'], info['peak_gpu_gib']), flush=True)
        return

    meta_path, best_path, state_path = (os.path.join(a.out, x) for x in ('meta.json', 'best.pt', 'state.pt'))
    if os.path.exists(meta_path):
        print('finished before, nothing to do', flush=True)
        return
    run_args = {'kind': a.kind, 'seed': a.seed, 'config': cfg, 'target': T['files_sha256']}
    st, best = new_state(cfg), None
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location='cpu', weights_only=False)
        if saved['args'] != run_args:
            raise SystemExit('state.pt was written with other arguments')
        model.load(saved['P'])
        opt.load_state_dict(saved['opt'])
        best, st = {k: v.to(dev) for k, v in saved['best'].items()}, saved['st']
        print('resumed after epoch %d' % st['epoch'], flush=True)
        del saved

    while st['stopped'] is None:
        epoch = st['epoch'] + 1
        sync(dev)
        t1 = time.perf_counter()
        total = torch.zeros(3, device=dev)
        for batch in batches(train_u, train_i, S['n_items'], cfg, a.seed, epoch):
            total += step(batch)
        loss, close, apart = (total / n_batch).tolist()
        t2 = time.perf_counter()
        if not np.isfinite(loss):
            raise SystemExit('loss is not finite at epoch %d' % epoch)
        recall, ndcg, nq = evaluate()
        st['train_seconds'] += t2 - t1
        st['hist'].append([epoch, recall, ndcg, loss, close, apart, st['lr']])
        better = after_epoch(st, epoch, ndcg, cfg)
        if better:
            best = {k: p.detach().clone() for k, p in model.P.items()}
        else:
            model.load(best)
            for group in opt.param_groups:
                group['lr'] = st['lr']
        print('epoch %d loss %.6f (%.6f + %.6f) %s recall@20 %.6f ndcg@20 %.6f (%d users) [%.0fs + %.0fs]%s' % (
            epoch, loss, close, apart, 'test' if gate else 'valid', recall, ndcg, nq, t2 - t1, time.perf_counter() - t2, ' *' if better else ''),
            flush=True)
        if a.stop_after and epoch == a.stop_after:
            print('stopping after epoch %d (--stop-after)' % epoch, flush=True)
            return
        if epoch % SAVE_EVERY == 0 and st['stopped'] is None:
            atomic_save({'P': model.state(), 'opt': opt.state_dict(), 'best': {k: v.cpu() for k, v in best.items()}, 'st': st,
                         'args': run_args}, state_path)

    atomic_save({'model': 'simplex', 'P': {k: v.cpu() for k, v in best.items()}, 'kind': a.kind, 'seed': a.seed,
                 'epoch': st['best_epoch'], 'config': cfg, 'n_users': S['n_users'], 'n_items': S['n_items']}, best_path)
    at_best = st['hist'][st['best_epoch'] - 1]
    out = dict(info, stopped=st['stopped'], epochs_run=st['epoch'], best_epoch=st['best_epoch'], history=st['hist'],
               train_seconds=st['train_seconds'], best_sha256=G.sha256_file(best_path))
    out.update({('gate_%s' if gate else 'best_valid_%s') % k: at_best[j] for k, j in (('recall20', 1), ('ndcg20', 2))})
    G.write_json(meta_path, out)
    if os.path.exists(state_path):
        os.remove(state_path)
    print(json.dumps({k: out[k] for k in out if k.startswith(('gate_', 'best_', 'stopped', 'epochs_run'))}), flush=True)


if __name__ == '__main__':
    main()
