"""Figure of Section 5 (bands.pdf) and the COCO figure of the appendix (coco.pdf).

python plot_bands.py [HISTOGRAMS]
HISTOGRAMS is histograms.tsv of the NanoBEIR study. Drawn from the records in ../../ranking_extension/results.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'ranking_extension/results'
INK, TEAL, ORANGE, GRID = '#192e43', '#00685e', '#ad4a03', '#e0e5eb'
LEVELS = [1, 3, 4, 5, 8, 11, 16]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.35, 'pdf.fonttype': 42, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK})


def read(path):
    with Path(path).open(encoding='utf8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def records(name, n):
    rows = [r for r in read(OLD / 'margin_pairs.tsv') if r['seed'] == 'mean' and r['dataset'] == name]
    assert sorted({int(r['bands']) for r in rows}) == LEVELS
    out = {}
    for key in ('preserved', 'direction'):
        block = [[int(r[key]) for r in rows if int(r['bands']) == v] for v in LEVELS]
        assert all(len(b) == n for b in block)
        out[key] = [sum(b) for b in block]
    return out


def panel(ax, title, counts, n, step):
    ax.set_title(title, loc='center', fontsize=8.2, pad=4.2, fontweight='bold', color=INK)
    ax.axvspan(2.62, 3.38, color='#ebeef1', lw=0, zorder=-2)
    if counts:
        for key, color, style, marker in [('preserved', TEAL, '-', 'o'), ('direction', ORANGE, '--', 's')]:
            o = marker == 'o'
            ax.plot(range(7), counts[key], ls=style, color=color, marker=marker, ms=4.8 if o else 3.1, markerfacecolor='white' if o else ORANGE,
                    markeredgewidth=1 if o else .55, lw=1.25 if o else 1.1, zorder=4)
    else:
        ax.text(3, n / 2, 'waiting for\nthe runs', ha='center', va='center', color='#d97a00', fontsize=8)
    ax.set_xticks(range(7), LEVELS)
    ax.set_xlim(-.35, 6.35)
    ax.set_ylim(-.06 * n, 1.06 * n)
    ax.set_yticks(range(0, n + 1, step))
    ax.grid(axis='y', color=GRID, lw=.65)
    ax.set_xlabel('Rank bands', labelpad=2.2)
    ax.get_xticklabels()[3].set_fontweight('bold')


def legend(fig, x, y):
    fig.legend(handles=[Line2D([], [], lw=1.4, marker='o', markersize=4, markerfacecolor='white', color=TEAL, label='MRR winner'),
                        Line2D([], [], lw=1.2, ls='--', marker='s', markersize=3, color=ORANGE, label='Winner and gap change')],
               loc='upper center', bbox_to_anchor=(x, y), frameon=False, ncol=2, fontsize=7.1, handletextpad=.5, columnspacing=1.4, handlelength=1.4)


def save(fig, name):
    for ax in fig.axes:
        ax.tick_params(length=0, pad=2.7)
        for edge in ax.spines.values():
            edge.set_visible(False)
    fig.savefig(HERE / name, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def bands(path=None):
    fig = plt.figure(figsize=(3.25, 1.62))
    nano, n = None, 120
    if path:
        rows = sorted(read(path), key=lambda r: int(r['bands_floor']))
        assert [int(r['bands_floor']) for r in rows] == [0, 2, 4, 8, 16, 32, 64]
        n = int(rows[0]['pairs'])
        nano = dict(preserved=[int(r['winner']) for r in rows], direction=[int(r['winner_and_direction']) for r in rows])
    panel(fig.add_axes([.075, .215, .395, .525]), 'a   WN18RR', records('wn', 10), 10, 2)
    panel(fig.add_axes([.590, .215, .395, .525]), 'b   NanoBEIR', nano, n, 20)
    legend(fig, .52, 1.035)
    save(fig, 'bands.pdf')


def coco():
    data = [r for r in read(OLD / 'coco_joint.tsv') if r['family'] == 'primary6']
    fig = plt.figure(figsize=(5.2, 1.85))
    left = fig.add_axes([.245, .215, .330, .610])
    labels = {'clip': 'CLIP', 'openclip': 'OpenCLIP', 'siglip2': 'SigLIP 2', 'qwen': 'Qwen'}
    for j, r in enumerate(data):
        if not j % 2:
            left.axhspan(j - .5, j + .5, color='#f2f5f7', lw=0)
        lo, v, hi = (100 * float(r[k]) for k in ('low', 'estimate', 'high'))
        color = TEAL if int(r['resolved']) else INK
        left.hlines(j, lo, hi, lw=1.4, color=color)
        left.vlines([lo, hi], j - .12, j + .12, lw=.85, color=color)
        left.scatter(v, j, s=12, color=color, zorder=3)
    left.axvline(0, ls='--', lw=.65, color=INK)
    left.set_yticks(range(6), [' − '.join(labels[k] for k in r['pair'].split('-')) for r in data], fontsize=7.0)
    left.set_ylim(5.5, -.5)
    left.set_xlim(-2.12, 2.78)
    left.set_xticks([-2, -1, 0, 1, 2])
    left.set_xlabel('1K minus 5K (pp)', labelpad=2.2)
    fig.text(.013, .905, 'a   Change in Recall@1 gap', fontsize=8.2, weight='bold')
    panel(fig.add_axes([.655, .215, .330, .505]), 'b   Certified pairs', records('coco', 6), 6, 2)
    legend(fig, .765, 1.035)
    save(fig, 'coco.pdf')


if __name__ == '__main__':
    bands(*sys.argv[1:2])
    coco()
