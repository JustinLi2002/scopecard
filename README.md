# Same Winner, Different Margins

Justin Li and Fenglin Zhao · [arXiv:2611.36400](https://arxiv.org/abs/2611.36400)

Release **v0.3.1** is the code and data archive of the second version of the paper. It holds ScopeCard (version 0.0.2), the data and programs behind the paper, and checks that run on a CPU. Data and results are those of
[v0.3.0](https://github.com/JustinLi2002/scopecard/releases/tag/v0.3.0). Two checks that could report a failure although all results agreed are corrected. The first version of the paper, with its studies of model panels, belongs to
[v0.1.0](https://github.com/JustinLi2002/scopecard/releases/tag/v0.1.0).

[Card library](https://justinli2002.github.io/scopecard/) · [Browser tool](https://justinli2002.github.io/scopecard/app/) · [NanoBEIR guide](NANOBEIR.md) · [Gowalla guide](GOWALLA.md) · [Ranking guide](RANKING.md)

## Check the NanoBEIR results

~~~sh
python -m pip install numpy matplotlib
python reproduce.py --tier nanobeir --out repro_out/nano
~~~

This takes about 40 seconds on a laptop. It reruns the prespecified analysis from the per-query scores of 16 systems, compares it with code written separately, and writes the numbers of the text,
Tables 9 to 16 and Figures 2, 3, 4 and 8 again. [NANOBEIR.md](NANOBEIR.md) says what each step covers, where every result is stored and how to repeat the runs.

## All checks

The Git repository leaves out the Gowalla scorer outputs (124 files, 568 MB) that the tiers `joint` and `gowalla` read. For these two and for `all`, use the complete archive, [scopecard-public-v0.3.1.zip](https://github.com/JustinLi2002/scopecard/releases/download/v0.3.1/scopecard-public-v0.3.1.zip).

Run the commands from the top folder with Python 3.11 or later. Keep its path short on Windows, and give each run its own `--out` folder to keep its log. A failed comparison returns a nonzero
exit code. We used Python 3.14.3, NumPy 2.5.1, SciPy 1.18.0, Matplotlib 3.11.0 and pytest 9.1.1 on Windows 11. Every tier also passes on Ubuntu 22.04 with Python 3.11.17, NumPy 2.4.6, SciPy 1.17.1,
Matplotlib 3.11.2 and pytest 9.2.0. No check needs a GPU, and none trains a model.

| `--tier` | Covers | Packages | Time | Downloads |
| --- | --- | --- | --- | --- |
| `nanobeir` | Section 4.1 and Appendix D | numpy, matplotlib | 40 s | none |
| `joint` | Simultaneous AUC intervals (Table 41) and the six models on Gowalla (Tables 33 to 40) | numpy | 15 s | none |
| `ranking` | Histogram bounds, COCO and same-size controls (Appendices N, O and P) | numpy, scipy, matplotlib | 2 min | none |
| `quick` | Tests of ScopeCard that need no data | numpy, pytest | 3 s | none |
| `gowalla --fetch` | Four models on Gowalla from saved scorer outputs: target, analyses, retuning, twelve tables | numpy | 5 min | 112 MB |
| `paper --fetch` | WN18RR from saved scorer outputs: two targets, analysis, tables and figures | numpy, matplotlib, LaTeX | 6 min | 12 MB |
| `cards --fetch` | Card library, browser page, all tests of ScopeCard, memory | numpy, pytest | 22 min | 3.8 GB |
| `all --fetch` | Everything but `quick` | all of the above | 40 min | 3.8 GB |

The times are from the Windows laptop. On a network drive a tier can take three times as long.

Inputs that are already at the paths in `inputs.json` under `experiments/pilot_data/` are used without `--fetch`. Their hashes are checked first. LaTeX needs the helvet, type1cm and underscore packages.
`--tier memory` runs the memory measurements alone. File names of the older figures and tables are descriptive, and numbers inside them predate the layout of the paper.

## Where the evidence is

| Subject | Files |
| --- | --- |
| NanoBEIR and BEIR | `experiments/retrieval_expansion/`, guide in [NANOBEIR.md](NANOBEIR.md) |
| Gowalla, six models and the retuning check | `experiments/results/gowalla/`, `experiments/gowalla_expansion/`, guide in [GOWALLA.md](GOWALLA.md) |
| WN18RR | `experiments/results/wn18rr_analysis/`, `experiments/results/wn18rr_runs/` |
| Rank histograms, COCO and same-size controls | `experiments/ranking_extension/`, guide in [RANKING.md](RANKING.md) |
| Simultaneous AUC intervals | `experiments/scripts/joint_auc.py`, `experiments/results/joint_auc/` |
| Audit of ten benchmarks, validation and costs of ScopeCard | `experiments/pilot_decidability.tsv`, `experiments/results/validation/`, `experiments/results/compute/`, `tool/library/cards/` |
| Designs, each with its later changes | `experiments/RETRIEVAL_EXPANSION_DESIGN.md`, `experiments/GOWALLA_EXPANSION_DESIGN.md`, `experiments/MEASURED_C_DESIGN.md`, `experiments/MEASURED_C_GOWALLA_DESIGN.md`, `experiments/GOWALLA_POSTHOC_20261211.md`, `experiments/GOWALLA_E2_SENSITIVITY.md`, `experiments/ranking_extension/COCO_LOCK.md` |
| Training programs, software versions and configurations | `experiments/scripts/`, `experiments/env/`, `experiments/configs/` |
| Figures and tables of the new studies | `experiments/manuscript/` |

`SHA256SUMS` covers every file of the complete archive except itself. `COPY_MAP.tsv` gives the source of each file, its hash there and what was changed, mostly paths and node names of the cluster.

## Use ScopeCard

~~~sh
python -m pip install ./tool
scopecard kg-wordnet --release WN18RR/ --wordnet WordNet-3.0/dict --name WN18RR --out card.json --md card.md
python -m http.server --directory tool/web/dist --bind 127.0.0.1
~~~

The last command serves the browser page on your machine. It loads Pyodide on first use and processes files in the browser. [tool/README.md](tool/README.md) describes every command.

## Licence and earlier studies

The code is under the MIT licence and the project's data under CC BY 4.0. [LICENSE](LICENSE) and [NOTICE](NOTICE) give the details and the terms of third parties. Collections, graphs, images and model weights stay
with their providers.

The files refer to two earlier studies as [P2] and [P3]:

- **[P2]** J. Li. Negative sampling can mask or exaggerate model advantages in biological benchmarks. Research Square preprint, version 4, 2026. https://doi.org/10.21203/rs.3.rs-11252843/v4
- **[P3]** J. Li. What a low-bias filter leaves out: measured performance on the excluded negatives of a drug–target interaction benchmark. ChemRxiv preprint, 2026. https://doi.org/10.26434/chemrxiv.15010766/v1
