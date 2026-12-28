# Gowalla with two other kinds of models: design

**Status.** A post hoc addition to the Gowalla experiment, planned in Section 9 of `RETRIEVAL_EXPANSION_DESIGN.md` (locked 2026-12-22 12:30)
and fixed here in detail before SimpleX or BSPM-EM was trained or scored on any real data. `GOWALLA_EXPANSION_LOCK.md` holds the SHA-256 of this
file and of all the code. What had been seen when this was written: the results of the first four models, and two facts about the training
graphs (their connected components and the lengths of the users' histories).

The experiment itself: `MEASURED_C_GOWALLA_DESIGN.md` (fixed 2026-12-08, results 2026-12-11). Degree matching near the user:
`GOWALLA_POSTHOC_20261211.md`. Terms and symbols below are theirs.

## 1. Question

The four models so far are popularity, matrix factorisation and LightGCN with two and three layers. The three trained ones are depths of one
implementation. Their six pairs gave three findings:

- on the full target every AUC difference keeps its sign and shrinks to 2 to 25% of its value on the benchmark's locations;
- among candidates near the user, the three pairs with popularity reverse and the others do not;
- with training degree matched as well, none of these three reverses. At equal degree the primary pair does, in two of five seeds and in the mean.

Do these statements hold for pairs with models built in other ways? Two more models widen the evidence to nine more pairs. They cannot show
what holds for recommenders in general.

## 2. What stays the same

The target (1,280,969 locations), the 29,858 query users, their 217,242 test positives, the roles of all pairs, the filter, the regions O and U,
the tie key, per-user AUC, Recall@20 and NDCG@20, all estimands, the bootstrap resamples and the outcome names. The scorer and the two analysis
programs of the earlier study are imported unchanged. Its 32 runs are read, not repeated.

## 3. The two models

Chosen by three conditions: a kind of model not in the study, official code, and a published Recall@20 on exactly this release (29,858 users,
40,981 locations), so that our runs can be checked. XSimGCL has no Gowalla result in its paper, and DirectAU uses its own random split.

### 3.1 SimpleX (Mao et al., CIKM 2021)

A user vector mixed with an attention-weighted sum of the user's training items, cosine scores, and a contrastive loss with 2,000 random
negatives per positive. No graph propagation.

- **Settings:** the official ones for this release, `SimpleX_gowalla_m1` (listed in `more_models.py`). Nothing is tuned. Negatives are drawn uniformly from the
  locations of the training set: O in E1, all locations of the target in E2.
- **Code:** re-implemented, because the official input holds one padded history per training pair and cannot be built for the target
  (3.7 million pairs, histories up to 1,908 items). The tests compare it with the official module, run unchanged: loss, gradients, optimiser steps
  and ranking vectors agree to 1e-9.
- **Attention.** The paper normalises the attention over the user's items. The released code normalises over the padded sequence, where each
  padded position adds 1 to the denominator. We follow the code, because the published value comes from it. The padded length is the longest history of the
  training set: 810 in the full release, 721 in E1 and 1,908 in E2. A user's history therefore weighs less in E2 than in E1, which is part of what
  training on the target with the official procedure means.
- **Choice of the epoch.** NDCG@20 after every epoch, with the official stopping rule (after an epoch without improvement the learning rate
  drops to a tenth and the best weights are restored; three such epochs in a row end the run; at most 100). The official run looks at the test file
  for this. E1 and E2 use `bench_valid` over O, like the earlier models.

### 3.2 BSPM-EM (Choi et al., SIGIR 2023)

A filter on the item-item graph with no training: one blurring step, a projection on the 448 largest singular vectors, one sharpening step.

- **Settings:** the paper's for Gowalla (T_b = 1, T_s = 2.5, one step each, beta = 0.2, Euler for blurring, RK4 for sharpening), and 448 factors from the
  command in the official README. The authors chose them; the paper mentions no validation split. We do not tune.
- **Code:** the official code multiplies by an item-item matrix, which on the target would have 1.3 million rows. We compute the same expression on the
  user side. The tests compare it with the official class, run unchanged, and with the dense formula.
- **Factors on the target.** Every connected component of the training graph has the singular value 1. The release graph is connected. The target
  graph has 3,458 components: one with 1,377,972 of the 1,388,061 nodes, all query users and all of O, and 3,457 small ones with 3,531 users and
  6,558 locations. The first 448 singular vectors of the whole graph would be an arbitrary choice among thousands of vectors of value 1. We take
  them on the component that holds the queries, which on a connected graph is the official definition. The 6,558 locations outside it get the score
  0 for every query. The gap after the 448th value is recorded.
- **Equal items.** Locations visited by exactly the same users have equal scores by definition. They are scored once, so that rounding cannot order
  them, and count as ties.
- The method is deterministic: one run in E1 and one in E2.

## 4. Reproduction

Runs of their own on the release's full training file, evaluated on the release test file with all 40,981 locations ranked and training items masked:
SimpleX with seed 0 and the official stopping on the test file, and BSPM-EM. **Each must reach a Recall@20 within 0.003 of the published value**
(0.1872 and 0.1920). NDCG@20 is recorded (published: 0.1557 and 0.1597). If one fails, no E1 or E2 run starts.

Section 9 of `RETRIEVAL_EXPANSION_DESIGN.md` says "E1 Recall@20". That was imprecise: E1 leaves out the 10% validation pairs, while the published values
come from the full training file. The gate is therefore a separate run, as it was for LightGCN, and enters no estimand.

The four release files used by the authors of SimpleX are ours: the MD5 values in their README are those of our copies.

## 5. Runs

| | SimpleX | BSPM-EM |
| --- | --- | --- |
| gate | seed 0 | 1 run |
| E1, trained on `bench_train` | seeds 0 to 4 | 1 run |
| E2, trained on `bench_train` and `extra` | seeds 0 to 4 | 1 run |

- **Time.** Before the runs start, 200 batches of SimpleX are timed on the target. If 100 epochs, the most a run can take, would need more than 72 hours, nothing starts.
- **All or nothing.** The analysis writes nothing until all 12 runs are complete, so no partial result can be seen. The two models enter the paper together. If the
  runs are not complete on 2027-01-08, they do not enter it.

## 6. Analysis

- **Pairs.** All 15 pairs of the six models: the six earlier ones as they were; BSPM-EM minus each of the other five; SimpleX minus each of the earlier four. K = 3 minus K = 2 stays the
  primary pair of the experiment.
- **Estimands.** Per-user AUC on the full target (E2_primary); near the user (S1); degree-matched (S2); without duplicate places (S3); near the user and
  degree-matched, in eight bins (E2_S1S2) and at equal degree (E2_S1exact). Recall@20 and NDCG@20 over O and over the target. The benchmark's own values (E1) and the
  training side (E2 minus E1 over O).
- **Seeds.** SimpleX seed s stands against seed s of MF and LightGCN. The single runs of BSPM-EM and popularity stand against every seed. BSPM-EM minus popularity is one comparison.
- **Intervals.** 95%, from the earlier study's 2,000 keyed resamples of users, and again by home cell; unadjusted. In addition simultaneous intervals for the 45 contrasts
  of the full target (each pair on O, on the target, and their difference; seed means; 10,000 draws), by the method of `scripts/joint_auc.py`.

## 7. How the results will be read

Counts are given over all 15 pairs and over the nine new ones. Outcomes are those of the seed means, by the earlier definitions: a reversal needs both intervals to
exclude zero, on opposite sides.

1. **Full target.** How many pairs keep a resolved sign, how many reverse, how many are unresolved on either side; how many differences are smaller on the target than on O, and
   the range of the ratio. If all 15 keep their sign and shrink, the present sentence is extended to 15 pairs. If any does not, the sentence that gives the count names it.
2. **Near the user.** Which pairs reverse. If they are pairs with popularity only, the present sentence is extended to the five pairs with popularity. Otherwise the others are named.
3. **Matched degree.** How many of the reversals near the user remain in the eight bins, and how many at equal degree. Both numbers are given.
4. **Top 20.** Outcomes for Recall@20 and the mean number of added locations in the top 20, for every model.
5. An outcome of the seed mean that fewer than four of the five seeds share is called seed-dependent. An outcome that changes with home cells is reported with both.

No statement will be made about causes, about which kind of model is better, or about recommenders in general. The main text gives the counts whatever they are. The
tables go to the appendix, marked as post hoc.

## 8. Checks

- **Before the first run** (`test_more.py`, on toy data, on the laptop before the lock and again on the cluster's processor and GPU): both models against the official code; the stopping rule against the 41 epochs of the official log;
  the eigenvalue routine against a dense solver; a run cut off and resumed ends with the same weights (on a GPU, the same loss to 0.1%); the scorer against direct comparison; the analysis of all 15 pairs in
  the six estimands against loops over pairs; nine kinds of damaged input are refused. The official BSPM class needs scipy and is skipped where that is missing.
- **Before any training, on the real data:** the new analysis program recomputes the four earlier models, and every number and outcome must equal the earlier study's.
  The 6,577 point values agreed on the laptop before the lock (largest difference 3.5e-10); the cluster repeats this with all intervals.
- **For every run:** blocked counts and lists equal direct comparison for 200 random users; the ranking over the target restricted to O is the ranking over O for every user; the
  counts by degree add up to S1. For BSPM-EM, the residual of every eigenpair is at most 1e-10, and a second search finds no larger eigenvalue that was missed.
- **In the analysis:** configuration, checkpoint and target of every run; candidate numbers of every user from the target arrays; every record and outcome of the four earlier models
  equals the earlier study's to 1e-9. If a check fails, nothing is written.

## 9. Jobs

The tests and the earlier results again (no GPU), then the GPU tests and the timing, then the gate, then the gate check, then the 12 runs, then the same 12 again for whatever was cut off, then the analysis. Estimated 15 to 35 GPU-hours, nearly all for the
five E2 runs of SimpleX. They share the limit of 8 GPUs with the retrieval study. The files of the earlier study are read only.

## 10. Deviations

1. 2026-12-23, before SimpleX or BSPM-EM was trained or scored on any real data. The first submission (code `d2eb7844d3d4`, 12/22) ended at the GPU test. The tests without a GPU and the
   comparison with the earlier results had passed. One test of Section 8 cuts a toy run of SimpleX off after epoch 7 and resumes it, so the toy run must last at least eight epochs. With the random
   numbers of a GPU it stopped by itself before epoch 7 and left no saved state. On the processor, 14, 13 and 13 of 24 seeds do the same in the gate, E1 and E2 settings; seed 1, which the
   test used, does not. `gowalla_expansion/added/test_more_gpu.py` runs the locked test with one change: it takes the first seed whose toy run lasts eight epochs. From six different first seeds
   all 26 checks of this part pass on the processor. Programs, settings, seeds and analysis of the study are as locked, and only the jobs from the GPU test on were submitted again
   (12/23, 13:41, code `6f8d050e8f2d`, jobs 5252291 to 5252296). The full log of the failed job shows 22 checks passed before that point and none failed.
