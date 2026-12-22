"""Train one Gowalla model (design Section 6): the reproduction gate, E1 or E2.

  gate  release space, the release's full training file; test Recall@20 every 20 epochs
        (epochs counted from 1, as in the official loop), stop after 5 evaluations in a row
        without improvement, a tie counting as an improvement (the official
        utility/helper.py early_stopping uses log_value >= best_value), at most 1,000 epochs.
        Reports the best test Recall@20 and the NDCG@20 of that evaluation (the official
        final report). Its checkpoints enter no estimand.
  E1    release space, trained on bench_train.
  E2    target space, trained on bench_train + extra.
        E1 and E2: Recall@20 on bench_valid over O, the user's training locations masked,
        every 10 epochs; stop after 5 evaluations in a row without an increase (the NGCF
        paper's "does not increase for 50 successive epochs"), at most 1,000 epochs. The
        first evaluation reaching the best value is kept as best.pt.
Configuration: the README's Gowalla command (--regs [1e-4] --embed_size 64 --lr 0.001
--batch_size 2048 --epoch 1000), K = 0 (MF), 2 or 3 layers.
Resumable: state.pt every 20 epochs and at the end; rerunning the same command continues.
--time-epochs N: timing only (Section 10): N training epochs and one full evaluation pass;
writes timing.json with seconds and memory, no metric and no checkpoint.

usage: python -I train_gowalla.py --target DIR --kind gate|E1|E2 --K 0|2|3 --seed S --out DIR
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gowalla_common as G  # noqa: E402
import gowalla_torch as GT  # noqa: E402


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def atomic_save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True)
    ap.add_argument('--kind', required=True, choices=['gate', 'E1', 'E2'])
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--decay', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--eval-block', type=int, default=2048)
    ap.add_argument('--time-epochs', type=int, default=0)
    ap.add_argument('--stop-after', type=int, default=0,
                    help='exit after this epoch without saving, as a killed job would (resume test)')
    a = ap.parse_args()
    run_args = {k: v for k, v in vars(a).items() if k not in ('device', 'eval_block', 'stop_after')}
    GT.setup_torch()
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    t_setup = time.perf_counter()
    T = G.load_target(a.target)
    S = G.build_space(T, a.kind)
    A = GT.norm_adj(S['n_users'], S['n_items'], S['train_u'], S['train_i'], dev)
    model = GT.LightGCN(S['n_users'], S['n_items'], a.K, a.seed, dim=a.dim, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, fused=(dev.type == 'cuda'))
    sampler = GT.Sampler(S['n_users'], S['n_items'], S['train_u'], S['train_i'], a.batch, a.seed)
    gate = a.kind == 'gate'
    every, patience = (20, 5) if gate else (10, 5)
    pos_csr = S['test'] if gate else S['valid']
    view = S['o_items']
    col_of = None
    if a.kind == 'E2':
        col_of = np.full(S['n_items'], -1, dtype=np.int64)
        col_of[view] = np.arange(len(view))
    view_key = torch.from_numpy(G.tie_key(T['n_locs'])[S['item_loc'][view]]).to(dev)
    q_user = torch.from_numpy(S['q_user']).to(dev)
    view_t = torch.from_numpy(view).to(dev) + S['n_users']
    t_setup = time.perf_counter() - t_setup

    def evaluate():
        with torch.no_grad():
            Fe = model.final(A)
            return GT.evaluate_topk(Fe[q_user], Fe[view_t], view_key, pos_csr, S['train_known'], col_of, dev,
                                    block=a.eval_block)

    def train_epoch(epoch):
        tot = torch.zeros(3, device=dev)
        for users, p, n in sampler.batches(epoch):
            u = torch.from_numpy(users).to(dev)
            p = torch.from_numpy(p).to(dev)
            n = torch.from_numpy(n).to(dev)
            loss, mf, emb = model.loss(A, u, p, n, a.batch, a.decay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += torch.stack([loss.detach(), mf, emb])
        tot = (tot / sampler.n_batch).tolist()
        if not np.isfinite(tot[0]):
            raise SystemExit('loss is nan at epoch %d' % epoch)
        return tot

    info = {'design': 'MEASURED_C_GOWALLA_DESIGN.md Section 6, fixed 2026-12-08', 'kind': a.kind, 'K': a.K,
            'seed': a.seed, 'config': {'lr': a.lr, 'regs': a.decay, 'batch_size': a.batch, 'embed_size': a.dim,
                                       'max_epochs': a.epochs, 'eval_every': every, 'patience': patience,
                                       'tie_counts_as_improvement': gate},
            'n_users': S['n_users'], 'n_items': S['n_items'], 'train_pairs': int(len(S['train_u'])),
            'batches_per_epoch': sampler.n_batch, 'target_files_sha256': T['files_sha256'],
            'code_sha256': G.sha256_files([os.path.abspath(__file__), GT.__file__, G.__file__]),
            'torch': torch.__version__, 'numpy': np.__version__,
            'device': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}

    if a.time_epochs:
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        secs = []
        for e in range(1, a.time_epochs + 1):
            sync(dev)
            t0 = time.perf_counter()
            train_epoch(e)
            sync(dev)
            secs.append(time.perf_counter() - t0)
        sync(dev)
        t0 = time.perf_counter()
        evaluate()
        sync(dev)
        info.update({'timing_only': True, 'setup_seconds': t_setup, 'epoch_seconds': secs,
                     'eval_pass_seconds': time.perf_counter() - t0,
                     'peak_gpu_gib': torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == 'cuda' else None})
        G.write_json(os.path.join(a.out, 'timing.json'), info)
        print('timing %s K=%d: epochs %s s, eval pass %.1f s, %d batches/epoch' % (
            a.kind, a.K, ['%.1f' % s for s in secs], info['eval_pass_seconds'], sampler.n_batch), flush=True)
        return

    state_path, best_path = os.path.join(a.out, 'state.pt'), os.path.join(a.out, 'best.pt')
    st = {'epoch': 0, 'hist': [], 'best': -1.0, 'best_epoch': None, 'bad': 0, 'stopped': None,
          'train_seconds': 0.0}
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location=dev, weights_only=False)
        if saved['args'] != run_args:
            raise SystemExit('state.pt was written with other arguments')
        with torch.no_grad():
            model.E.copy_(saved['E'].to(dev))
        opt.load_state_dict(saved['opt'])
        st = saved['st']
        print('resumed after epoch %d' % st['epoch'], flush=True)

    def save_state():
        atomic_save({'E': model.E.detach().cpu(), 'opt': opt.state_dict(), 'st': st, 'args': run_args}, state_path)

    epoch = st['epoch']
    while st['stopped'] is None:
        epoch += 1
        if epoch > a.epochs:
            st['stopped'] = 'max_epochs'
            break
        sync(dev)
        t0 = time.perf_counter()
        loss, mf, emb = train_epoch(epoch)
        sync(dev)
        st['train_seconds'] += time.perf_counter() - t0
        st['epoch'] = epoch
        if epoch % every == 0:
            t1 = time.perf_counter()
            rec, ndcg, nq = evaluate()
            st['hist'].append([epoch, rec, ndcg, loss, mf, emb])
            improved = rec >= st['best'] if gate else rec > st['best']
            if improved:
                st['best'], st['best_epoch'], st['bad'] = rec, epoch, 0
                atomic_save({'E': model.E.detach().cpu(), 'K': a.K, 'kind': a.kind, 'seed': a.seed, 'epoch': epoch,
                             'n_users': S['n_users'], 'n_items': S['n_items']}, best_path)
            else:
                st['bad'] += 1
                if st['bad'] >= patience:
                    st['stopped'] = 'early_stopping'
            print('epoch %d loss %.5f=%.5f+%.5f %s recall@20 %.5f ndcg@20 %.5f (%d users) [%.0fs + %.0fs]%s' % (
                epoch, loss, mf, emb, 'test' if gate else 'valid', rec, ndcg, nq, st['train_seconds'],
                time.perf_counter() - t1, ' *' if improved else ''), flush=True)
        if epoch % 20 == 0 or st['stopped']:
            save_state()
        if a.stop_after and epoch == a.stop_after and not st['stopped']:
            print('stopping after epoch %d without saving (--stop-after)' % epoch, flush=True)
            return
    save_state()
    hist = np.array(st['hist'])
    out = dict(info, stopped=st['stopped'], epochs_run=st['epoch'], train_seconds=st['train_seconds'],
               history=st['hist'], best_epoch=st['best_epoch'], best_sha256=G.sha256_file(best_path))
    if gate:
        i = int(np.argmax(hist[:, 1]))          # first evaluation with the maximum, as the official report
        out.update(gate_best_recall20=float(hist[i, 1]), gate_ndcg20_at_best=float(hist[i, 2]),
                   gate_best_epoch=int(hist[i, 0]))
    else:
        out.update(best_valid_recall20=float(st['best']))
    G.write_json(os.path.join(a.out, 'meta.json'), out)
    print(json.dumps({k: out[k] for k in out if k.startswith(('gate_', 'best_', 'stopped', 'epochs_run'))}), flush=True)


if __name__ == '__main__':
    main()
