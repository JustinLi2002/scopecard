# Reproducing Gowalla

This guide starts with the first four models. [Two more models](#two-more-models)
were added later.

For the separate exploratory check across model pairs, run
**`python reproduce.py --tier joint`**. It needs only NumPy and the archived
scorer outputs. Within each benchmark, a shared set of 10,000 bootstrap draws
covers the retained gap, the target gap and their signed change for every pair.
It checks the point estimates against both primary archives, then checks all
63 contrasts and the table against `experiments/results/joint_auc/`.
Only the primary configurations enter this analysis. The selected settings
and nearby-candidate analyses below are outside its scope.

Run the following from the complete archive. The Gowalla tier uses only
Python and NumPy. The original cluster analyses used Python 3.11 and NumPy
1.26.4. The command also works with newer NumPy installed in a local environment.

```sh
python -m pip install numpy
python reproduce.py --tier gowalla --fetch
```

For offline use, place the four LightGCN files and the compressed SNAP check-ins
at the paths listed in `inputs.json` under `experiments/pilot_data/` and omit
`--fetch`. Only the entries `gowalla-release` and `gowalla-checkins` are needed.
The program checks all five SHA-256 hashes. The release is pinned to LightGCN
commit `b067ec05f16a24e0e1efe63cd82385f0c469af20`. The SNAP file is
`loc-gowalla_totalCheckins.txt.gz`. These sources remain with their providers.

Use `--out DIR` to select a separate output directory. By default the step log
is `repro_out/timing.tsv` and new outputs are under `repro_out/gowalla/`.
A failed check gives a nonzero exit code. With `--keep-going`, independent
steps can continue. Keep a short extraction path on Windows.

## What the command verifies

1. The shipped files match `SHA256SUMS` before and after the replay.
2. The target rebuilt from SNAP and LightGCN matches all 16 recorded hashes.
   Eight acceptance checks include the card's exclusion statistics, positive
   masking, the split and agreement with the independent cluster build.
3. The two archived seed-0 gate runs meet the Recall@20 criterion. Their
   test-based stopping is confined to this reproduction gate. The command checks
   the archived brute-force comparisons on 500 users for each of four settings
   and runs the synthetic analysis tests and real-target checks locally.
4. The main analysis reads all 32 runs. Each of E1 and E2 has a deterministic
   popularity baseline and five seeds each for MF, LightGCN K = 2 and K = 3.
   It verifies hashes and run metadata, reconstructs per-user quantities, and
   recomputes 2,000 bootstrap replicates with both user and home-cell clustering.
   It checks 5,169 records, including ten gate records, and 432 decisions.
5. The separate post hoc analysis reads 16 degree-class count files linked to
   the E2 runs. It checks the S1 reconstruction against the fresh main analysis,
   then recomputes 1,706 records and 144 decisions for the two matched targets.
6. The exploratory E2 check reselects each depth's hyperparameters using
   validation Recall@20 on seeds 0 and 1. It verifies the selection lock,
   reuses ten original runs, and checks 22 new runs. It compares 1,592 records
   and 168 decisions, including user and home-cell intervals, with the archive.
7. All twelve LaTeX tables are regenerated from fresh records. GPU accounting
   includes the tuning jobs, using elapsed seconds and allocated GPUs.

Record keys, row counts and query counts must match. The maximum allowed
absolute difference for a point estimate or interval endpoint is 1e-12.
Categories, run tables, summaries, accounting tables and the twelve LaTeX files
must match byte for byte. Input hashes and metadata must agree. The NumPy
version is logged separately, the S1 reconstruction discrepancy allows the
same 1e-12 numerical tolerance, and original and distributed analysis code hashes
are checked against `COPY_MAP.tsv`. Scheduler logs and machine timings are
historical observations.

## Finding the evidence

All paths below are relative to `experiments/`.

| Evidence | Files |
|---|---|
| Prespecified comparisons and dated decisions | `MEASURED_C_GOWALLA_DESIGN.md`, `results/recommendation/SOURCE_TARGET.md` |
| Later matching design and reading rule | `GOWALLA_POSTHOC_20261211.md` (English rendering with original hashes) |
| Target, split, eight checks | `results/gowalla_target/`, `results/gowalla/cluster_acceptance.json` |
| Gates, pre-run scorer checks and timing | `pilot_data/hpc_fetch/gw_20261210/runs/`. The two gate metadata files also sit beside E1 and E2 for the analysis. |
| Training metadata, candidate counts and top-20 lists | `results/gowalla/runs/{E1,E2}/` |
| Main estimates, intervals, categories and seed details | `results/gowalla/analysis/` from `scripts/analyze_gowalla.py` and `scripts/summarize_gowalla.py` |
| Post hoc counts and results | `results/gowalla/posthoc/{counts,analysis}/` from `scripts/count_gowalla_local.py` and `scripts/analyze_gowalla_local.py` |
| Main comparison table | `results/gowalla/tables/pairs_body.tex` |
| Appendix tables | `models_auc`, `models_top20`, `pairs`, `pairs_top20`, `sensitivity`, `posthoc`, `seeds`, `e1_pairs`, `training` in the same directory |
| Exploratory retuning design | `GOWALLA_E2_SENSITIVITY.md` |
| Selection, outputs and paired estimates | `results/gowalla/tuning/` from `scripts/gowalla_sensitivity.py` |
| Retuning tables | `tuning_screen.tex` and `tuning_check.tex` in `results/gowalla/tables/` |
| Compute | `results/compute/`, `scripts/gpu_hours_gowalla.py` |

To regenerate just the tables without downloading the inputs, run from the
package root with both analysis directories in place.

```sh
python -B experiments/scripts/gowalla_manuscript.py tables experiments/results/gowalla/analysis repro_out/tables
python -B experiments/scripts/gowalla_tuning_tables.py experiments/results/gowalla/tuning repro_out/tables
```

## Boundary of the replay

Training, full scoring and the creation of the degree-class counts require
the original checkpoints or retraining. The archive ships the recorded
counts, top lists and metadata. It excludes raw check-ins, checkpoints and
private job logs. The replay uses CPU only. Its end-to-end check starts with
the public inputs for target construction and the saved model outputs for
statistical analysis. It does not rerun the GPU jobs.

For an independent training run, use a fresh working directory. The
`scripts/hpc/gw_*.sbatch` templates show the original commands and
`gw_tasks.txt` specifies the 32 runs. Adapt the example paths and scheduler
options to the local system. The training environment used PyTorch 2.4.0
with CUDA 12.4 and NumPy 1.26.4. Build the target, run the gates and checks,
then train and score E1 and E2. Keep E2 checkpoints for the local degree counts.
The early scorer checks precede the K = 0 correction recorded in Section 13
of the design. The formal runs use the corrected scorer. The scripts
`test_gowalla_toy.py` and `test_gowalla_local.py` include optional PyTorch tests.

## Two more models

SimpleX and BSPM-EM were added later under a design of their own, fixed before either was trained on real data
(`GOWALLA_EXPANSION_DESIGN.md`, `GOWALLA_EXPANSION_LOCK.md`). The command
`python reproduce.py --tier joint` also checks this study from its records.
It recomputes every difference between two models and every outcome from its
intervals, compares the four earlier models with their own study, and writes
Tables 33 to 40 and the numbers of the text again, byte for byte.

| Evidence | Files, relative to `experiments/gowalla_expansion/` |
|---|---|
| Models, training, scoring and analysis | `more_models.py`, `train_simplex.py`, `fit_bspm.py`, `score_more.py`, `analyze_more.py` |
| Estimates, intervals, outcomes and simultaneous intervals of 15 pairs | `stored/analysis/` |
| Settings and checks of every run, reproduction of the published values | `stored/runs/{gate,E1,E2}/` |
| Tables 33 to 40 | `../manuscript/tables_gowalla6/` from `added/paper_more.py` |
| Tests, some of them against the official code | `test_more.py`, `added/test_more_gpu.py`, `official/` |

The counts of the two added models for single users take 119 MB and are not
included. The records hold the values of every model and seed, their
differences and all intervals. `python -I -B test_more.py` needs PyTorch and,
for the official BSPM class, SciPy.

`locked_20261222/DESIGN.md` is the design as it was locked. Section 10 of the
design above logs what changed later. Files from which paths of the cluster were removed have
other hashes than in the lock. `COPY_MAP.tsv` gives the hash of each original.
Two scripts named in the lock only moved files to the cluster and are left out.

## Exploratory retuning

The second study uses the original split. The two screening seeds choose
configurations on validation data. Seeds 2 through 4 check the choices on the
same users. The seeds are fixed in each bootstrap. The original and tuned
systems share test queries, so the difference in the candidate effect uses
the same bootstrap draws. NDCG@20 is secondary. A sign change alone does
not establish a reversal.

To retrain, use the same software and code as the original runs. From a
fresh output folder run gowalla_sensitivity.py with phases screen (indices
0 through 15), select, follow (indices 0 through 7), then analyze. Each
phase takes --target, --base (the original runs directory), --records
(the original analysis records.tsv) and --out. Use --index in the indexed
phases. The CPU replay uses the archived runs and requires neither a GPU nor
the checkpoints. Metadata labels identify the original training procedure.
The follow-up design records the grid and the choice of evaluation seeds.
