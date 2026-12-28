"""Figure of Section 3.3 (ten.pdf): what ten benchmarks exclude, and how closely simple rules reproduce five of them.

python plot_ten.py
Same stored values as figB1_benchmarks (../../scripts/make_figures.py, whose lists of benchmarks and lookups it imports), drawn lower and in the style of
the other figures of this draft. Nothing is computed here. Written on 2026-12-25.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
sys.dont_write_bytecode = True
import make_figures as old  # noqa: E402

plt = old.plt
INK, TEAL, ORANGE, GRID, MUTED = '#192e43', '#00685e', '#ad4a03', '#e0e5eb', '#66717d'
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.6, 'pdf.fonttype': 42, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK})


def style(ax):
    ax.grid(axis='x', color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2)
    for side in ax.spines:
        ax.spines[side].set_visible(False)


def main():
    reg = old.registry()
    fig = plt.figure(figsize=(6.75, 1.78))
    ax = fig.add_axes([.232, .175, .285, .735])
    names = []
    for i, (slug, unit, field, *_) in enumerate(old.BENCH[::-1]):
        names.append(f"{reg[slug]['name']} · {unit}")
        if field is None:
            ax.text(.01, i, old.NO_CARD_SHORT[slug], va='center', fontsize=5.9, color=MUTED)
            continue
        w = old.card(slug)['exclusion'][field]
        ax.barh(i, w, height=.6, color=ORANGE, lw=0)
        ax.text(w + .015, i, f'{w:.4f}', va='center', fontsize=6.1)
    ax.set_yticks(range(len(names)), names, fontsize=6.3)
    ax.set_xlim(0, 1.16)
    ax.set_ylim(-.55, len(names) - .45)
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('W, excluded share at the evaluated unit', labelpad=2)
    style(ax)
    fig.text(.0, .945, 'a', weight='bold', fontsize=8)

    ax = fig.add_axes([.65, .175, .195, .735])
    rows = [(s, old.card(s)['rule_diagnosis']) for s in ('wn18rr', 'yago3-10', 'ogbl-citation2', 'gowalla', 'amazon-book')][::-1]
    for i, (slug, rule) in enumerate(rows):
        best, stated = rule['best'], rule.get('stated')
        if stated:
            ax.plot([stated['jaccard'], best['jaccard']], [i, i], color='#a9b3bd', lw=.9, zorder=2)
            ax.plot([stated['jaccard']], [i], 'o', ms=6.8, mfc='none', mec=TEAL, mew=.9, zorder=4)
        ax.plot([best['jaccard']], [i], 'o', ms=3.8, color=TEAL, zorder=3)
        ax.text(1.05, i, best['verdict'].replace('approximately', 'approx.'), va='center', fontsize=6.1, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [reg[s]['name'] for s, _ in rows], fontsize=6.3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-.55, len(rows) - .45)
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('Jaccard similarity with the release', labelpad=2)
    style(ax)
    ax.legend(handles=[plt.Line2D([], [], ls='', marker='o', ms=6.4, mfc='none', mec=TEAL, mew=.9, label='stated rule'), plt.Line2D([], [], ls='', marker='o', ms=3.8, color=TEAL, label='best rule found')],
              loc='lower left', bbox_to_anchor=(-.04, .97), ncol=2, frameon=False, handletextpad=.2, columnspacing=1.2, borderaxespad=0, fontsize=6.4)
    fig.text(.54, .945, 'b', weight='bold', fontsize=8)
    fig.savefig(HERE / 'ten.pdf', metadata={'CreationDate': None, 'ModDate': None})
    print('wrote', HERE / 'ten.pdf')


if __name__ == '__main__':
    main()
