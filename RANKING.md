# COCO, histogram bounds and paired controls

NanoBEIR has a guide of its own, [NANOBEIR.md](NANOBEIR.md).

## Offline checks

Use Python 3.11 or later, NumPy, SciPy and Matplotlib. We tested Python 3.14.3, NumPy 2.5.1, SciPy 1.18.0 and Matplotlib 3.11.0. Use a short extraction path on Windows. From the directory containing reproduce.py, run

~~~sh
python reproduce.py --tier ranking --out replay/ranks
~~~

The runner checks input hashes, runs the synthetic tests and writes fresh tables and the numeric index to `replay/ranks/ranking/`. A second step draws Figures 2, 3, 4 and 8 into `replay/ranks/replay/figures/`. It compares results to the references in `experiments/ranking_extension/results/`. A failed assertion or comparison returns a nonzero status. Table values use an absolute or relative tolerance of 1e-11. Histogram frequencies must agree exactly. Matplotlib versions and fonts may affect PDF bytes, so a rendering difference is only reported. Do not use Python optimization flags.

## What the archive checks

- The ranking tier replays the ranking analysis and the clustered intervals from reduced data. It checks the WN18RR inputs against 52 archived scorer files. The Gowalla tier also reconstructs the paired user inputs after rebuilding the target from public files. Run `python reproduce.py --tier gowalla --fetch --out replay/gw` for that check. Cached inputs at the paths in inputs.json can replace the download.
- The ranking tier runs independently of the other graph tiers.
- For WN18RR, `wn_units.npz` contains 6,266 rows per fit. The arrays give strict outrankers and ties on retained and excluded candidates, in that order. Shared arrays give the two capacities, triple cluster, relation and prediction side. The 25 learned fits span five seeds per model. Popularity is excluded from the ten-pair resolution analysis.
- For Gowalla, `gw_pair.npz` contains the differences between the two- and three-layer fits, averaged over seeds, for 29,858 users. Columns give retained, full and the two endpoints under a size-matched uniform sample. The analysis uses paired user draws. These inputs contain no location histories.
- For COCO, each `coco_counts/*_ranks.npz` contains the two counts of images outranking the reference, for each of 25,000 captions. Each block of five captions belongs to one image. Resampling uses the same image blocks across all models. Fixed minus full is the orientation of the plotted changes. The paper also describes the equivalent increase in the second model's lead.

## Evidence map

All relative paths below start in `experiments/ranking_extension/`.

| Evidence | Code and data |
| --- | --- |
| Appendix N, order and margin | `bounds.py`, `ablation.py`, `margin_check.py`, `margin_audit.py`, `test_margin_check.py` |
| Figures 4a and 8, Table 42 | `../manuscript/figures/plot_bands.py`, `results/coco_joint.tsv`, `results/margin_pairs.tsv`, `results/margin_strata.tsv` |
| Appendix O, Tables 43 and 44 | `coco.py`, `coco_confirm.py`, `coco_replay.py`, `results/coco_scores.tsv`, `results/coco_all.tsv`, `results/coco_identification.tsv`, `results/coco_fits.tsv` |
| Same-size candidate controls in Appendix P | `units.py`, `controls.py`, `paired.py`, `results/paired_checks.tsv` |
| Recorded timing and precision checks | `provenance/*_run.json`, `results/coco_fits.tsv`, `results/coco_versions.json` |
| Numeric index | `paper_numbers.py`, `results/paper_numbers.json` |

The 462 rows in margin_pairs cover seven resolutions. Each resolution has ten WN18RR seed means, 50 matched-seed comparisons and six COCO comparisons. The 120 additional WN18RR rows hold capacities fixed, then also relation and side. Repeated views of a pair are dependent. The five-band order check was chosen on WN18RR and fixed before COCO. The change-in-lead and additional matching checks are post hoc.

## Releasing only separate histograms

Run from `experiments/ranking_extension/`. No third-party library is needed.

~~~sh
python -I -B margin_check.py
python -I -B margin_check.py --all
python -I -B margin_check.py --strata
python -I -B margin_check.py --tau 0.01
~~~

The first command sees only counts in retained rank bands 1, 2, 3–4, 5–8 and 9+. The second coarsens the finer histograms for both datasets. The third checks the two additional WN18RR groupings and their collapse to the original frequencies. The last uses an illustrative minimum gain in MRR units.

Orient each gap toward the retained leader. To determine a preserved winner, the lower bound must clear zero. To determine the direction of change, the interval must also clear the old gap on one side. With rounded ties the outer interval may be conservative. The attained values use explicit within-group assignments. One positive gap below the old gap and one above it show that both changes are possible under the stated matching model. Each fit allows independent matchings. These are logical ranges for recorded queries. Sampling intervals use the paired records separately.

## Optional upstream COCO work

The [correction note](experiments/ranking_extension/CORRECTION.md) records a change after the first run. The main analysis uses lowercased SigLIP 2 inputs. The ranking tier also checks all six original and corrected changes with their own simultaneous intervals using the extra counts in `results/original_siglip2.npz`. See `case_sensitivity.py` and `results/case_sensitivity.tsv`. The original text-only update utility requires the initial private embedding cache. A fresh run below uses the corrected preprocessing directly and does not require that cache.

The CPU replay starts from counts. It does not repeat inference, timings or the floating-point spot checks. No media, caption strings, embeddings or pretrained parameters are redistributed. The [protocol](experiments/ranking_extension/COCO_LOCK.md), [source list](experiments/ranking_extension/COCO_PLAN.md) and [execution notes](experiments/ranking_extension/COCO_RUN.md) describe the original run. Six manifests in `provenance/` record dataset and model identifiers, revisions and file hashes. `results/coco_manifest.tsv` also records the original index hash. The protocol copy generalizes a local computing facility reference. COPY_MAP.tsv records the original digest.

For a fresh inference run use a disposable copy of the **complete archive**, with the dependencies in `results/coco_versions.json`, a compatible GPU and access to the listed public sources under their respective terms. Change into `experiments/ranking_extension/`. Run `python -B coco.py fetch --target NAME` once per source (images, text, clip, openclip, siglip2, qwen). These downloads total about 9 GB. Run `python -B coco.py prepare`. For each checkpoint first use `python -B coco.py smoke --target NAME --device cuda --batch N`, then replace `smoke` with `encode` after checking the output. Batch sizes were 64, 24, 48 and 4 in the order above. Finally run `python -B coco.py report`, `python -B coco_confirm.py` and `python -B check_coco.py`. These upstream commands write into that copy. Compare results with a pristine extraction. GPU precision and software versions can affect near ties.
