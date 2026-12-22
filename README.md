# Same Winner, Different Margins

Justin Li and Fenglin Zhao · [arXiv:2611.36400](https://arxiv.org/abs/2611.36400)

ScopeCard research archive **v0.2.0** accompanies the second version of the paper. The audit tool remains at **0.0.2**. This archive adds Gowalla, COCO, simultaneous intervals and the analysis of what survives when query-level matches are removed. The [v0.1.0 archive](https://github.com/JustinLi2002/scopecard/releases/tag/v0.1.0) preserves the first version, including the separate model-panel studies.

[Card library](https://justinli2002.github.io/scopecard/) · [Browser tool](https://justinli2002.github.io/scopecard/app/) · [Ranking guide](RANKING.md) · [Gowalla guide](GOWALLA.md)

## Reproduce the ranking comparisons

The archive includes the counts and code behind Figure 4 and Tables 23–25. The main COCO results use lowercased SigLIP 2 captions. The [correction record](experiments/ranking_extension/CORRECTION.md) explains the change after the initial run. The repository leaves out the Gowalla scorer outputs (124 files, 568 MB) that the **joint** and **gowalla** tiers read. For those tiers use the complete archive, [scopecard-public-v0.2.0.zip](https://github.com/JustinLi2002/scopecard/releases/download/v0.2.0/scopecard-public-v0.2.0.zip). In a clone or an extracted copy, run the commands below with Python 3.11 or later. The ranking tier runs offline on CPU. It needs no model weights, private keys, images or external services.

~~~sh
python -m pip install numpy scipy matplotlib
python reproduce.py --tier ranking --out repro_out/ranking
~~~

For a shorter check using only the Python standard library, run `python -I -B experiments/ranking_extension/margin_check.py`. It reads only the two five-band summaries. The WN18RR summaries determine all ten seed-averaged winners and none of the ten directions of change in their leads. The COCO summaries determine all six winners and all six directions of change.

[Ranking replay guide](RANKING.md) covers the inputs, evidence and optional inference scripts. The ranking tier checks the WN18RR counts against 52 scorer files. The Gowalla tier reconstructs the paired user differences. Neither step trains models.

## Graph comparisons and audit

A quick way to inspect the graph AUC comparisons is to run the following command in the extracted directory with Python 3.11 or later and NumPy installed. No downloads or GPU are needed.

```sh
python reproduce.py --tier joint --out repro_out/joint
```

The command reads the archived scorer outputs. It checks all primary AUC point estimates before recomputing the simultaneous intervals in Appendix K. It compares 63 rows and the LaTeX table against `experiments/results/joint_auc/`. Within each benchmark it uses the same 10,000 draws for all pairs and all three quantities. The last quantity is the signed gap on the full target minus the signed gap on retained candidates. This post hoc analysis holds the trained models fixed.

## Other checks

Run each command from the extracted folder. Use a short path on Windows. The full environment used for these checks includes Python 3.14.3, NumPy 2.5.1, pytest 9.1.1 and Matplotlib 3.11.0. For the figures, install LaTeX with the helvet, type1cm and underscore packages.

```sh
python -m pip install numpy scipy pytest matplotlib
python reproduce.py --tier quick --out repro_out/quick
python reproduce.py --tier gowalla --fetch --out repro_out/gowalla
python reproduce.py --tier paper --fetch --out repro_out/paper
python reproduce.py --tier cards --fetch --out repro_out/cards
```

- **quick** runs the tests that require no data. Data-dependent tests are part of **cards**.
- **gowalla** rebuilds the target, verifies archived gates, recomputes the original analyses, local degree matching and exploratory retuning, and checks twelve tables, GPU time and the same-size Gowalla control. See [GOWALLA.md](GOWALLA.md). The five public input files total about 112 MB.
- **paper** covers WN18RR. It rebuilds the two targets, reruns the analysis from archived counts and checks the summary, figures and GPU time. It needs WordNet and WN18RR, about 41 MB.
- **cards** rebuilds the card library and the browser page, runs the full tests and includes memory measurements. Public inputs total about 3.9 GB. The **memory** tier runs the memory checks separately.
- **all** runs ranking, paper, gowalla, joint and cards. The figures and tables have descriptive filenames. Their internal numbering predates the manuscript layout.

With cached inputs at the paths in `inputs.json` under `experiments/pilot_data/`, omit `--fetch`. The input hashes are checked before use. Each tier writes a timing log and fresh results to `repro_out/`. Supply a different `--out DIR` to retain separate logs. A failed comparison returns a nonzero exit code. The reproduction commands use stored outputs and do not retrain neural models.

## Evidence in the paper

| Subject | Location |
| --- | --- |
| ScopeCard, its interface and examples | `tool/README.md`, `tool/library/cards/`, `tool/site/index.html` |
| Audit, validation and costs | `experiments/pilot_decidability.tsv`, `experiments/results/validation/`, `experiments/results/compute/` |
| Designs and deviations | `experiments/MEASURED_C_DESIGN.md`, `experiments/MEASURED_C_GOWALLA_DESIGN.md`, `experiments/GOWALLA_POSTHOC_20261211.md`, `experiments/GOWALLA_E2_SENSITIVITY.md` |
| WN18RR pairs, queries and sensitivities | `experiments/results/wn18rr_analysis/`, `experiments/results/wn18rr_runs/` |
| Gowalla and retuning | `experiments/results/gowalla/` |
| Simultaneous intervals | `experiments/scripts/joint_auc.py`, `experiments/results/joint_auc/intervals.tsv` |
| Training, analysis and software versions | `experiments/scripts/`, `experiments/env/`, `experiments/configs/` |
| COCO, histogram bounds and size-matched controls | `experiments/ranking_extension/`, [evidence map](RANKING.md#evidence-map) |

`SHA256SUMS` covers every distributed file except itself. `COPY_MAP.tsv` records file provenance and the relationship between the original script hashes and distributed files. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and third-party attributions. Benchmark inputs remain with their providers.

## Use ScopeCard

```sh
python -m pip install ./tool
scopecard kg-wordnet --release WN18RR/ --wordnet WordNet-3.0/dict --name WN18RR --out card.json --md card.md
python -m http.server --directory tool/web/dist --bind 127.0.0.1
```

The last command serves the browser interface locally. It loads Pyodide on first use and processes files in the browser.

## Earlier studies referenced in the files

- **[P2]** J. Li. Constructed negatives determine the population a benchmark can rank over. Research Square preprint, 2026. https://doi.org/10.21203/rs.3.rs-11252843/v2
- **[P3]** J. Li. What a low-bias filter leaves out: measured performance on the excluded negatives of a drug–target interaction benchmark. ChemRxiv preprint, 2026. https://doi.org/10.26434/chemrxiv.15010766/v1
