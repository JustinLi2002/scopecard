"""Main figure of the NanoBEIR study, from the result tables of retrieval_expansion/analyze.py.

python plot_nanobeir.py RESULTS [OUT.pdf] [LIMIT]
LIMIT: panel (b) shows only pairs whose lead on NanoBEIR is at most this many points (their number is printed).
(a) lead on NanoBEIR's documents against the lead on the full collections, same queries; (b) NanoBEIR as released against all of BEIR;
(c) median error of a gap against the number of documents encoded. Each pair is drawn with the system ahead on NanoBEIR first.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK, TEAL, ORANGE, BLUE, GRID, SHADE = '#192e43', '#00685e', '#ad4a03', '#4a56b8', '#e0e5eb', '#ebeef1'
MARK = {'bm25': (ORANGE, 's', 2.9), 'gte-large': (BLUE, 'D', 2.7), '': (TEAL, 'o', 3.1)}      # pairs with BM25, other pairs with gte-large, the rest
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.35, 'pdf.fonttype': 42, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK})


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def leads(rows, x, y):
    out = []
    for r in rows:
        a, b = float(r[x]), float(r[y])
        s = 1 if a >= 0 else -1
        out.append((s * a, s * b, int(r['doc_resolved']), next((k for k in ('bm25', 'gte-large') if k in (r['first'], r['second'])), '')))
    return out


def scatter(ax, pts, fill, limit=None):
    if limit:
        print(sum(p[0] <= limit for p in pts), "of", len(pts), "pairs within", limit, "points")
        pts = [p for p in pts if p[0] <= limit]
    for x, y, hit, group in sorted(pts, key=lambda p: ('', 'gte-large', 'bm25').index(p[3])):
        color, marker, size = MARK[group]
        ax.plot(x, y, marker=marker, ms=size, mfc=color if hit or not fill else 'white', mec=color, mew=.6, ls='', zorder=3, alpha=.9)
    top = max(p[0] for p in pts) * 1.06
    low = min(0, min(p[1] for p in pts)) - .06 * top
    high = max(top, max(p[1] for p in pts) * 1.06)
    ax.set_xlim(-.03 * top, top)
    ax.set_ylim(low, high)
    ax.plot([0, top], [0, top], color=INK, lw=.6, ls='--', zorder=1)
    ax.axhline(0, color=INK, lw=.6, zorder=1)
    return top, low, high


def main(folder, out, limit=None):
    pairs, budget = read(folder / 'pairs_ndcg.tsv'), {r['rule']: r for r in read(folder / 'budget.tsv')}
    fig = plt.figure(figsize=(6.75, 1.72))
    ax = [fig.add_axes([x, .265, w, .610]) for x, w in ((.052, .262), (.385, .262), (.728, .262))]
    scatter(ax[0], leads(pairs, 'nano', 'nano_queries_full_corpus'), True)
    ax[0].set_xlabel("On NanoBEIR's documents", labelpad=2)
    ax[0].set_ylabel('On full collections', labelpad=1)
    top, low, high = scatter(ax[1], leads(pairs, 'released', 'full'), False, limit)
    for xy, w, h in (((1, low), top - 1, 1 - low), ((-.03 * top, 1), 1 + .03 * top, high - 1), ((-.03 * top, low), 1 + .03 * top, max(-1 - low, 0))):
        ax[1].add_patch(Rectangle(xy, w, h, color=SHADE, lw=0, zorder=0))
    ax[1].set_xlabel('On NanoBEIR as released', labelpad=2)
    ax[1].set_ylabel('On all of BEIR', labelpad=1)
    lines = [('+ BM25, top 100, 1,000', TEAL, 'o', ['nano only', 'bm25 100', 'bm25 1000']), ('+ BM25 and bge-base', ORANGE, 's', ['nano only', 'both 100', 'both 1000']),
             ('+ random documents', '#6b7785', '^', ['nano only', 'uniform 100', 'uniform 1000', 'uniform 10000'])]
    for label, color, marker, rules in lines:
        x, y = zip(*((float(budget[r]['documents_encoded']), float(budget[r]['median_abs_error'])) for r in rules))
        ax[2].plot(x, y, color=color, marker=marker, ms=3.4, lw=1.2, label=label, zorder=3)
    ax[2].set_xscale('log')
    ax[2].set_ylim(0, 1.45 * max(float(budget[r]['median_abs_error']) for *_, rules in lines for r in rules))
    ax[2].set_xticks([60_000, 100_000, 300_000, 1_000_000], ['60k', '100k', '300k', '1M'])
    ax[2].minorticks_off()
    ax[2].set_xlim(52_000, 1_150_000)
    ax[2].set_xlabel('Documents encoded', labelpad=2)
    ax[2].set_ylabel('Median, 91 pairs', labelpad=1)
    ax[2].legend(frameon=False, fontsize=6.6, loc='upper right', bbox_to_anchor=(1.03, 1.05), handlelength=1.3, handletextpad=.5, labelspacing=.2, borderaxespad=0)
    for a, t in zip(ax, ('a   Lead, same queries', 'b   Lead, released benchmarks', 'c   Error of a gap')):
        a.set_title(t, loc='left', fontsize=8.2, fontweight='bold', pad=4, x=-.13)
        a.grid(color=GRID, lw=.5, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=2.5)
        for e in a.spines.values():
            e.set_visible(False)
    fig.legend(handles=[Line2D([], [], ls='', marker=MARK[k][1], ms=MARK[k][2] + .3, color=MARK[k][0], label=t) for k, t in (('bm25', 'pairs with BM25'), ('gte-large', 'other pairs with gte-large'), ('', 'remaining pairs'))]
               + [Line2D([], [], ls='', marker='o', ms=3.4, mfc='white', mec=INK, mew=.6, label='open in (a): change not resolved')],
               loc='lower left', bbox_to_anchor=(.0, -.05), ncol=4, frameon=False, fontsize=6.8, handletextpad=.2, columnspacing=1.2)
    fig.savefig(out, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'nanobeir.pdf', *map(float, sys.argv[3:4]))
