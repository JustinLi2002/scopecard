# Measured c on Gowalla — experiment design (second domain)

**Status:** design fixed 2026-12-08. The authors took the six decisions in Section 12 at their proposed defaults the same day, after the two revisions listed below. **The design was fixed before any model was trained or scored.**

**Since then (2026-12-10):** the target is built and accepted on the laptop and on HPC, and the timing, the two gate runs and the scorer checks are done. All four go criteria hold, so the authors decided **go** and locked **tier 1** the same day, ten days earlier than planned (Section 13). No E1 or E2 model had been trained at that point.

**Revised later on 2026-12-08, after comments on the draft:**
- Section 1: the estimand is stated in one sentence, and the threshold statement is made exact.
- Sections 4 and 15: a fixed tie key, the per-user Recall/NDCG check and the margin to break-even.
- Section 5: S2 on the common degree support.
- Section 6: K = 3 vs K = 2 is the primary pair.
- Section 7: "no longer resolved" is added.
- Sections 10 and 15: end-to-end timing, and fallback tiers locked on 12/20 with all-or-nothing inclusion.

**Second revision, also 2026-12-08:**
- Section 6: validation is checked every 10 epochs with a patience of 5 checks, still 50 epochs.
- Section 15: the fallback has one tier only (E2 on seeds 0–2, MF kept), and the WN18RR cut is drafted during the runs.

**Why Gowalla.** On 2026-12-08 Gowalla was proposed as the most feasible second domain for a measured c before the submission deadline: its raw source is public and already audited, and its ScopeCard card exists. A hard go/no-go on 2026-12-20 decides whether the experiment goes past the pipeline stage (Section 15).

**Selection criterion.** Section 4 of the project plan (omitted here) set the criterion for the first benchmark. Its part (c), "trainable on the local RTX 4070", does not hold here: E2 is far too large for the laptop (Section 10), so the runs go to HPC.

**What has run so far: a timing-only test (2026-12-08).**
- **What it was:** a test on the laptop GPU using the graph structure of the release's training file and of all distinct SNAP pairs. It used random embeddings and random negatives, with 3 warm-up and 15 timed steps per configuration.
- **What it was not:** no model was trained to convergence and nothing was evaluated.
- **Results:** its numbers are in Section 10.
- **Cost:** it made the laptop unusable for more than ten minutes. No further heavy work runs on the laptop without asking first.

**Terminology:** as in `MEASURED_C_DESIGN.md`, "prespecified", not "pre-registered". This is an internal, dated document.

**Relation to the WN18RR design.** The sections follow `MEASURED_C_DESIGN.md`. The lessons of its Sections 13–14 are built in from the start:
- the training-side contrast lists everything that changes (Section 3);
- U intrusion is computed at scoring time (Section 4);
- a leakage-type check is prespecified (S3, Section 5);
- the multiple-comparison statement is part of the decision rules (Section 7);
- the S2 wording is the clarified one, and S2 compares the regions on a common degree support (Section 5).

## 1. Question

The Gowalla benchmark keeps 40,981 of the 1,280,969 locations in the SNAP check-in data. This is the release of the NGCF and LightGCN papers (29,858 users and 40,981 locations).

Its stated rule is the 10-core. The NGCF paper describes it as "retaining users and items with at least ten interactions". The rule is approximately reproduced from the source: the maximal 10-core has Jaccard 0.999901 with the release over users and locations (70,839 of 70,846; ScopeCard card `tool/library/cards/gowalla.json`).

Unlike WN18RR, the exclusion here follows a stated, checkable rule. It is also extreme: a test user's mean excluded share is W̄ = 0.968032.

The experiment asks three questions:

1. **Magnitude.** How much does each model's per-user AUC on the benchmark's own test positives change when the excluded locations are admitted as candidates? The same question is asked for Recall@20 and NDCG@20.
2. **Ranking.** Does any model comparison that the benchmark resolves change sign on the declared target, or does an unresolved one become resolved?
3. **Mechanism check.** How much of any O–U difference goes with the excluded locations being rarer (degree), farther from the user (geography), or duplicate venues?

**The estimand in one sentence.** For the 29,858 release users, with their test positives fixed, what happens to model differences when the candidate catalogue grows from the 40,981 release locations to all 1,280,969 SNAP locations?

**What W̄ implies before any training.**
- **The threshold.** W̄ = 0.968032 gives c* = |Δ_O|/W̄ ≈ 1.033 |Δ_O|.
  - Δ_O here is the difference between the same two E2 checkpoints over O, on the same queries and under the same filter, as the paper's corollary requires.
  - The target sign is opposite to Δ_O's exactly when c·sign(Δ_O) exceeds c*.
  - The E1-O vs E2-O difference is a separate quantity (Section 3).
- **W̄ does not decide the sign.** W̄ is the weight of U in the mixture; it does not say which region decides the sign.
  - If the two models nearly tie on U, Δ_target ≈ (1 − W̄)·Δ_O keeps Δ_O's sign at about 3% of its size.
  - The covariance term is small here, because W_u varies only from 0.967987 to 0.968757.
- **Status of these statements.** Both are properties of this benchmark's W̄, known before any training. They are not results; the measured c decides which case holds.

## 2. Declared target population

**Build.** The target will be built by `scripts/build_gowalla_target.py` into `results/gowalla_target/`, with the acceptance checks below in `scripts/accept_gowalla_target.py`.

**Declaration it follows.** The build follows the declaration of 2026-10-18 (`results/recommendation/SOURCE_TARGET.md`). That declaration requires one snapshot, one positive mask and an explicit positive reference before any measured-c training.

- **Snapshot.** SNAP `loc-gowalla_totalCheckins.txt.gz` (check-ins from February 2009 to October 2010).
  - sha256 `c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0`, 105,470,044 bytes.
  - 6,442,892 check-ins, each with user, time, latitude, longitude and location.
  - Replay input: `pilot_data/recsys/raw_gowalla/`; audit in `results/recommendation/gowalla_source_audit.log`.
- **Universe.** The snapshot's users A and locations B, and R = its distinct (user, location) pairs, with repeated visits counted once.
  - Counts: 107,092 users, 1,280,969 locations, 3,981,334 pairs.
  - An absent pair is an absence of record, not a dislike (SOURCE_TARGET.md).
- **Identity.** The release's `user_list.txt` and `item_list.txt` map its ids directly onto SNAP user and location ids: 70,839 ids, none unmapped or merged.
- **Regions.** O = the 40,981 release locations; U = B \ O, which is 1,239,988 locations. **W_rule = 0.968008** (the location share of U).
- **Positive mask.** R.
  - The release is R induced on its own users and locations (`results/recsys/gowalla_scope.txt`), so inside the release rectangle the release and R agree pair for pair.
  - The raw maximal 10-core has 7 locations that the release lacks, carrying 94 pairs. They are ordinary U locations and pairs.
- **Queries and positive reference.** The 29,858 release users are the queries. Their positives are the release's 217,242 test pairs (`test.txt`), all in O: 7.3 per user on average.
- **Pair roles.**
  - `bench_test`: the 217,242 release test pairs.
  - `bench_valid`: a random 10% of the 810,128 release training pairs, seed 20261208, with a pair returned to training whenever its removal would leave a release user or location without a training pair. This one split is fixed once and serves E1 and E2. Section 6 explains why.
  - `bench_train`: the rest of the release training pairs.
  - `extra`: R minus the release's 1,027,370 pairs, which is 2,953,964 pairs.
- **Training sets.**
  - E1 training set = `bench_train`.
  - E2 training set = `bench_train` + `extra`, about 3.68 million pairs.
  - Every user and location of the target has at least one E2 training pair, so no node is cold.
  - If decision 4 adds a query-side estimand, its held-out pairs leave `extra` (Section 4).
- **Filtering.** A query's candidates are all locations minus every location the user has in R (training, validation, test and `extra` pairs).
  - Restricted to O, this equals the benchmark's own filter, because the release is R induced on its entities.
  - The target filter gives W̄ = 0.968032 over the 29,858 queries (W_q from 0.967987 to 0.968757; card).

**Acceptance checks.** All must pass before any training:

1. The snapshot's sha256 and record count are as above.
2. The universe counts are 107,092 users, 1,280,969 locations and 3,981,334 pairs.
3. Release identity and positives:
   - every release id maps;
   - every release training and test pair is in R;
   - R restricted to release users × release locations is exactly the release (1,027,370 pairs).
4. |O| = 40,981 and |U| = 1,239,988.
5. W_q recomputed for the 29,858 queries matches the card: mean, minimum, median and maximum to 6 decimals.
6. Pair roles:
   - the pair roles partition R;
   - no `bench_test` or `bench_valid` pair is in either training set;
   - every release user and location has a `bench_train` pair;
   - every target user and location has an E2 training pair;
   - reported: the final size of `bench_valid` after the back-filling, its share of the 810,128 release training pairs, and the number of users with at least one validation pair.
7. Coordinates. A location's coordinate is the most frequent (latitude, longitude) among its check-ins; ties go to the smallest pair. The check counts locations with more than one distinct coordinate and locations with an invalid one (|lat| > 90, |lon| > 180, or exactly (0, 0)).
8. A byte-identical rebuild on HPC before any training there.

**Composition table.** The build writes one, as in WN18RR Section 2. It gives:
- O's and U's E2 training-degree distributions (median, 90th percentile, share with degree 1);
- U's share among each user's local candidates (S1);
- the share of locations with a co-located duplicate (S3).

The card already gives the depth profile on the raw data, with users and locations pooled. The 10th, 25th, 50th, 75th and 90th percentiles of depth are 1, 1, 2, 3 and 6 for excluded units, and 12, 16, 25, 54 and 109 for kept units. U is rarer than O by construction (Section 11).

## 3. Two experiments

| | E1: benchmark as published | E2: declared target |
|---|---|---|
| Training data | `bench_train` (the release's training file minus `bench_valid`) | E2 training set (Section 2) |
| Graph and negative-sampling pool | 70,839 nodes; training negatives drawn from O | 1,388,061 nodes; training negatives drawn from all locations |
| Positive reference | the 217,242 release test pairs | the same pairs |
| Candidates scored | O only | O and U, enumerated (no sampling) |
| Model selection | `bench_valid`, over O | `bench_valid`, over O |
| Answers | reproduction; benchmark ranking | magnitude, ranking on the target, c |

- **E1 vs the release's own files.** E1 differs from the release's training file only by the `bench_valid` carve-out. The NGCF and LightGCN papers describe this carve-out; the released files lack it (Section 6).
- **E1 cannot score U.** Embedding models trained in E1 have no vectors for U locations. LightGCN propagates learned vectors over the graph but has no free vectors for unseen nodes. The WN18RR deployment test (a benchmark-trained model reading the E2 graph) therefore has no counterpart here.
- **Training-side effect (E2-O vs E1-O).** It is reported separately from the evaluation-side effect (E2-O vs E2-U), and the two are never summed.
  - **What changes:** the training pairs (`extra` is added), and with them the propagation graph and the negative-sampling pool.
  - **What does not change:** identity (direct mapping), queries, positives and the filter on O (Section 2).
  - The changes are listed because WN18RR's Section 14, item 1 showed that an unlisted protocol change gets mistaken for a training effect.

## 4. Estimands and metrics

**Primary metric: per-user AUC.** For a query user u with positives P_u and filtered candidates C_u = O_u ∪ U_u:

- AUC_u(S) = share of (positive, candidate) pairs, p ∈ P_u and n ∈ S, in which p is scored above n; ties count 1/2.
- **Exact decomposition:** AUC_u(C) = (1 − W_u)·AUC_u(O) + W_u·AUC_u(U), with W_u = |U_u| / |C_u|. The positives are the same in all three, so the identity holds with several positives per user.
- **Target score** = mean over the 29,858 users of AUC_u(C). The region scores are the means of AUC_u(O) and AUC_u(U).

This is the per-query identity of the paper's Proposition 1(b) (Decomposition). It is chosen because it carries the identification argument, not because it is the field's headline.

**Model pair (A, B).** As in WN18RR Section 4:
- δ_O,u, δ_U,u, Δ_O and Δ_U;
- the exact Δ_target;
- c̄ = Δ_O − Δ_U;
- the W_u-weighted c of the paper's corollary, c = c̄ + Cov_u(W_u, c_u)/W̄;
- c* = |Δ_O| / W̄;
- the **margin to break-even**, c·sign(Δ_O) − c*, with an interval from the same bootstrap replicates. Its point estimate is positive exactly when Δ_target and Δ_O have opposite signs. Without a reversal, it says how far the pair is from one.

The exact Δ_target is the reported quantity. The approximation error Cov_u(W_u, c_u) is reported with it.

**Ties.**
- **AUC:** scores tie when they are equal as float32, and a tie counts 1/2.
- **Top-20 lists:** exact ties are ordered by one fixed key that is independent of region and of positive status: a random permutation of all location ids, drawn once with seed 20261208 and shared by the rankings over O and over C. Popularity scores tie massively, so this matters at rank 20.
- **Consequence:** every positive is in O, so the ranking over C, restricted to O, is the ranking over O. For each user and checkpoint, Recall@20 and NDCG@20 over C therefore cannot exceed their values over O. This is an acceptance check (Section 15). The information is in the size of the drop, in which models drop more, and in whether the order of models changes.

**Secondary metrics.** These follow the field's convention and are not linear in the mixture:

- **Recall@20 and NDCG@20,** with the official definitions:
  - recall is over the user's test positives;
  - NDCG uses binary gains, with the ideal DCG over min(|P_u|, 20) positions (the official C++ evaluator).
  - They are computed over O (the benchmark's number) and over C. The ranked list holds the user's candidates plus the user's positives.
- **U intrusion,** computed at scoring time from each user's top 20 over C:
  - the mean number of U locations in it;
  - the share of users with at least one;
  - the share of (user, positive) pairs in the top 20 over O that drop out of the top 20 over C.
  - In WN18RR the top-10 part could not be computed from the stored counts (its Section 13, item 2).

The secondary metrics are reported for every model and pair, and carry no identification claim.

**No query-side estimand by default (decision 4).** WN18RR kept one (`u_test`). If a query-side estimand is added:
- **Sample:** a random sample of `extra` pairs of the same size as `bench_test` (seed 20261208), held out from E2 training so that both ends keep a training pair.
- **Strata:** release user with a U location; non-release user with any location.
- **Reporting:** apart from the primary estimand, never mixed into W or c.

## 5. Sensitivity analyses (prespecified)

S1–S3 are computed at scoring time, for E2.

- **S1 Local candidates.**
  - **Rule:** keep only candidates whose coordinate falls in a 1° × 1° cell (latitude and longitude rounded down) holding at least one of the user's E2 training locations. Positives are always kept.
  - **Dropped users:** users left with no O or no U candidate are dropped from S1, and their number is reported.
  - **Invalid coordinates:** locations with an invalid coordinate are not local candidates.
  - **Purpose:** this is the counterpart of WN18RR's type restriction. It removes candidates that no plausible system would rank for this user, so that distant U locations cannot make U easy.
- **S2 Degree-matched U.**
  - **Bins** of E2 training degree: 1, 2, 3–4, 5–9, 10–19, 20–49, 50–99, 100+.
  - **Rule:** per query, only the bins that hold both O and U candidates are used (the common support). O is restricted to them, and U is reweighted within them to O's bin distribution there. A user with no common bin is dropped from S2.
  - **S2 target score:** (1 − W_u)·AUC_u(O on the common support) + W_u·AUC_u(reweighted U). The mixture weight is the original W_u: only U's degree mix changes.
  - **Coverage, reported with every S2 result:** the mean share of O candidates retained, the number of users retained, and the mixture weight used.
  - **Difference from WN18RR:** WN18RR's S2 kept all of O and reweighted U over the bins holding U candidates (`analyze_wn18rr.py`, `s2_auc_u`). That cannot match O's full distribution when O has mass in bins U lacks. Restricting both sides compares the regions on the same support.
  - **Same-degree comparison:** the 10-core peels users as well as locations, so U can include locations of degree 10 and more; the composition table reports how many. Those bins compare kept and excluded locations of the same degree.
  - **Decision rule:** if an O–U difference, or a pair's reversal, vanishes under S2, it is reported as a rarity effect, meaning the result is sensitive to degree composition. It is not attributed to the eligibility rule, and rarity is not claimed to be the mechanism. This is WN18RR's rule with its Section 14, item 2 clarification.
- **S3 Co-located duplicates removed.**
  - **Rule:** drop from each query's candidates every location whose coordinate equals that of a location the user has in R.
  - **Purpose:** check-in data can hold the same venue under several ids; acceptance check 7 and the composition table say how often. A duplicate of a positive, counted as a negative, would penalise models that rank it well.
  - **Relation to WN18RR:** this is the prespecified counterpart of WN18RR's post hoc reverse-triple check (its Section 13, item 3).

## 6. Model ladder

| Tier | Model | Configuration | Published Gowalla Recall@20 / NDCG@20 |
|---|---|---|---|
| T0 | popularity: score(i) = number of distinct training users at location i | none | — |
| T1 | MF-BPR: the LightGCN code with K = 0 propagation layers | otherwise the official Gowalla command | — |
| T2 | LightGCN, K = 2 | the official command with `--layer_size [64,64]` | 0.1777 / 0.1524 |
| T2 | LightGCN, K = 3 | the official README command: `--regs [1e-4] --embed_size 64 --layer_size [64,64,64] --lr 0.001 --batch_size 2048 --epoch 1000` | 0.1823 / 0.1555 |

- **Sources.**
  - The published values are from He et al. 2020, Table 3 of the arXiv version (`papers/lightgcn_2002.02126.txt`), which reports LightGCN and NGCF at 1–4 layers.
  - The README's Gowalla log for the K = 3 command reports 0.18236 / 0.15539 at its best test evaluation.
  - The paper's text gives a mini-batch size of 1024. The README command, whose log is the gate reference, uses 2048, and we use the README command.
- **No tuning by us.** The configuration is used unchanged in E1 and E2.
  - **Defaults where the command is silent** come from the pinned official code (`pilot_data/recommendation/lightgcn_sources.json`, commit b067ec05):
    - layer weights 1/(K+1);
    - adjacency D^-1/2 A D^-1/2 without self-loops (`adj_type pre`);
    - BPR loss with softplus;
    - L2 on the batch's layer-0 embeddings, divided by the batch size;
    - Adam;
    - normal initialisation with standard deviation 0.01 (the code's initialiser; the paper's text says Xavier).
  - **Sampler:** distinct users drawn uniformly per batch, each with one positive and one uniform negative outside its training locations; n_train // batch + 1 batches per epoch.
- **Primary pair: K = 3 vs K = 2.** It is the pair the write-up interprets first.
  - It is chosen on its published gap: +0.0046 Recall@20 and +0.0031 NDCG@20. Its AUC gap is what E1 and E2 measure.
  - The closest published pair, K = 4 vs K = 3 (+0.0007 Recall@20, −0.0005 NDCG@20), is not run. K = 4 is not the README configuration, and by the measured per-layer increment it costs about 18% more per E2 epoch than K = 3.
  - All 6 pairs are reported in full, in either tier (Section 15). Both tiers keep MF in E2, so the ladder always spans a non-learned baseline, a model without propagation and the propagation model at two depths.
- **NGCF is not run.** At the release scale one NGCF epoch took about six times a LightGCN K = 3 epoch on the laptop (Section 10), and the E2 graph has 20 times as many nodes. As a transductive model it could not score U in E1 either.
- **Implementation.** A PyTorch re-implementation of the official TensorFlow 1 code, so that training and scoring share one code base and one environment.
  - The pinned official files are the reference for every default.
  - Neither the official repository nor the PyTorch port the paper links has a licence, so no code is copied from them.
- **Seeds:** 0–4 for every learned model in each experiment.
- **Reproduction gate.** It runs before any E1 or E2 run.
  - **Runs:** seed-0 LightGCN K = 3 and K = 2, trained on the full release training file under the official code's own protocol: test evaluation every 20 epochs, stop after 5 evaluations without improvement.
  - **Pass:** the best Recall@20 is within 0.005 of 0.1823 (K = 3) and of 0.1777 (K = 2).
  - **Test access:** these two runs are the only ones that see the test set during training. Their checkpoints enter no estimand.
  - **If there is a gap:** it is reported. Only implementation bugs are fixed; there is no retuning.
- **Early stopping (E1 and E2).** This follows the strategy the NGCF paper states and the LightGCN paper adopts:
  - "From the training set, we randomly select 10% of interactions as validation set";
  - "premature stopping if recall@20 on the validation data does not increase for 50 successive epochs".
  - **Validation metric:** Recall@20 on `bench_valid`, computed over O with the user's training locations masked, evaluated every 10 epochs.
  - **Stopping:** stop after 5 evaluations in a row without improvement, which is the stated 50 epochs, with at most 1,000 epochs ("Typically, 1000 epochs are sufficient", He et al. 2020). The best evaluated checkpoint is kept.
  - **Why every 10 epochs:** the official code evaluates every 20 epochs with a patience of 5 evaluations (100 epochs). Checking every 10 epochs keeps the papers' 50-epoch patience at a tenth of the cost of checking every epoch. This matters in E1, where a validation pass is not small next to a training epoch. In E2 it is small either way.
  - **Why a carve-out:** the released files have no validation set, and the official code stops on the test set. The carve-out restores the stated protocol.
  - **E2 selection over O:** selection is over O in E2 as well (benchmark practice; WN18RR decision 1). E1 and E2 use the same `bench_valid`.

## 7. Comparisons and decision language

- **Resolved:** a pair is resolved in a region when the 95% interval of its Δ excludes zero.
- **Reversal:** Δ_O and Δ_target are both resolved, with opposite signs.
- **Newly resolved:** Δ_O is unresolved and Δ_target is resolved.
- **No longer resolved:** Δ_O is resolved and Δ_target is not. With W̄ this high, this is the expected pattern when the models nearly tie on U (Section 1). It is added here because WN18RR's language had no name for it.
- **Distance from reversal:** for every pair, the margin to break-even of Section 4, with its interval, whatever category the pair falls in.
- **Reporting:** every pair, every seed and the seed mean. The paired statistic Δ_U − Δ_O comes from the same bootstrap replicate.
- **Multiple comparisons, stated in advance.** WN18RR clarified this only after its results (its Section 14, item 3). Here it is fixed now:
  - no correction is applied;
  - one pair, K = 3 vs K = 2, is designated in advance (Section 6); the others are labelled as unadjusted wherever they appear;
  - intervals are per pair and per estimand, unadjusted across the reported pairs and the estimands;
  - they cover user resampling with the trained seeds held fixed;
  - wherever a single pair's result is highlighted, the write-up says so.
- **Magnitude:** per model, AUC(U) − AUC(O) with an interval, plus Recall@20(C) − Recall@20(O) and NDCG@20(C) − NDCG@20(O).
- **Scope of statements:** a reversal, or its absence, is stated for that pair on this target and is not extended to other targets or benchmarks.

## 8. Uncertainty

- **What is sampled:** candidates are enumerated, so the only sampling is over query users and seeds.
- **Bootstrap:** 2,000 replicates over the 29,858 query users, each user carrying all of its positives. Keyed RNG streams make every interval reproducible.
- **Sensitivity:** clustering by home cell, the 1° × 1° cell holding most of the user's E2 training locations (ties go to the smallest cell id).
- **Seeds:** the seed spread is reported next to the bootstrap intervals, not folded into them.

## 9. Outputs and provenance

- **Per model × seed × (user, positive):** n_O, n_U, O_above, O_ties, U_above, U_ties, the positive's score, and the user and location ids. From these, AUC follows exactly in every region.
- **Per model × seed × user:** the composition of the top 20 over O and over C (positives, O and U locations), for Recall@20, NDCG@20 and U intrusion.
- **S1–S3:** the same counts within the restricted candidate sets; for S2, per degree bin.
- **`meta.json` per run:** configuration, code commit, data hashes, checkpoint SHA-256, best epoch and timing.
- **Weights:** kept on HPC (about 355 MB per E2 checkpoint); their hashes and the counts are fetched.
- **Statistics:** a keyed `records.tsv` (design `gowalla` / estimand / subject / seed / quantity). Manuscript numbers are `\val{}` tags checked by `check_manuscript.py`.

## 10. Compute and environment

**Laptop timing-only test, 2026-12-08** (RTX 4070 Laptop GPU, 8 GB; see the status note):

| Per epoch, official sampler | E1 graph (70,839 nodes, 810,128 pairs) | all SNAP pairs, an upper bound for E2 (1,388,061 nodes, 3,981,334 pairs) |
|---|---|---|
| MF (K = 0), batch 2048 | 1 s | 128 s |
| LightGCN K = 1, batch 2048 | 2 s | 194 s |
| LightGCN K = 3, batch 2048 | 3 s | 304 s (peak GPU memory 3.8 GiB) |
| NGCF K = 3, batch 1024 | 20 s | not measured (the test was stopped) |

- **Size of E2.**
  - At the 1,000-epoch cap, E2's three learned models × 5 seeds come to about 950 laptop GPU-hours, with K = 2 interpolated at about 250 s per epoch.
  - For scale, the README's K = 3 run stopped at epoch 879.
- **No training or scoring on the laptop.** The laptop is the authors' daily machine and was unusable during the 12/08 test.
- **HPC** (A100/L40S; 8 GPUs at a time per user in October) runs all training and scoring.
  - Its speed on this workload is unmeasured.
  - **The first HPC connection measures end to end** (Section 15). A training epoch alone would underestimate the cost: every 10 epochs also run a validation pass over O, and every run ends with blocked scoring of 29,858 users × 1,280,969 locations, including S1–S3. So it measures, per model:
    - one training epoch in E1 and in E2;
    - one full validation pass in E1 and in E2;
    - the throughput of blocked scoring with S1–S3, on a user subsample.
  - The work is batched into about five connections.
- **Laptop, CPU only:**
  - building and checking the target (about 1–2 minutes and 1–2 GB of RAM, announced before each run);
  - unit tests on toy graphs;
  - analysis of fetched counts.
- **Environment:** an HPC conda prefix env with the laptop env's pinned versions (Python 3.11, torch 2.4.0 cu124, numpy 1.26.4).
- **Resumable training:** training saves resumable state every 20 epochs, so a job can continue across HPC wall-time limits.
- **Bit-reproducibility:** sparse products on GPU may be nondeterministic. The 5 seeds show the size of the effect.

## 11. Threats and limits stated in advance

- **The rule is stated and reproduced.** The release is the source's maximal 10-core up to 7 locations. The experiment measures the effect of the release's location set, which follows that rule.
- **Rarity is built in.** A degree rule defines the exclusion, so U is far rarer than O. S2 is the guard; its bins of degree 10 and more hold any U locations excluded through peeled users.
- **Geography.** The target spans the world, so most U candidates are far from the user and easy to rank low. S1 is the guard.
- **Duplicate venues.** S3 is the guard.
- **Implicit negatives.** An unvisited location is not a dislike. This holds in O and U alike (SOURCE_TARGET.md).
- **E2 changes the training data** (Section 3). The training-side effect is reported separately.
- **The split is the release's.**
  - It is random by interaction. NGCF: "we randomly select 80% of historical interactions of each user to constitute the training set".
  - Timestamps are not used, and a temporal target is out of scope.
- **The configuration at the E2 scale.** The published configuration is used unchanged on a graph with 20 times as many nodes. E2 results are for that configuration, not for re-tuned models.
- **Implementation.** It is a re-implementation; the gate guards it.
- **Multiple comparisons.** One pair is designated in advance; all reported pairs have unadjusted intervals (Section 7).
- **Scope.** This is a second benchmark in a second domain. It is still not a prevalence estimate.
- **Time.** If the prespecified runs do not finish in time, the experiment is not in the submission (Section 15). The outcome plays no part in that decision.

## 12. Decisions (the authors, 2026-12-08, all at the proposed defaults)

1. **Target and positive reference:** Section 2 as written. The target is the SNAP check-ins as distinct pairs; the queries are the 29,858 release users; the positives are the release's test pairs.
2. **Model selection:** one fixed 10% carve-out shared by E1 and E2, with Recall@20 on validation over O checked every 10 epochs, stopping after 5 checks without improvement (50 epochs), at most 1,000 epochs. The final validation share and the number of users with a validation pair are reported. The two runs with the official test-based stopping serve the gate only. The alternative is a fixed epoch count taken from the README log, with no validation set.
3. **Ladder:** T0 popularity, MF (K = 0), and LightGCN with K = 2 and K = 3. K = 3 vs K = 2 is the primary pair. NGCF is not run.
4. **Query-side estimand:** none (the default). The alternative is the held-out `extra` sample of Section 4.
5. **Compute:** all training and scoring on HPC. The laptop does CPU work only, and each run is announced first.
6. **Go/no-go and inclusion:** Section 15. It sets the hard criteria on 12/20 and the one fallback tier (E2 on seeds 0–2, all models kept). The tier is locked on 12/20. Inclusion in the submission depends on that tier being complete by 1/7, not on the result.

## 13. Deviations from the fixed design

Each deviation must be dated and decided before any result it could depend on exists. Anything added after a result is labelled post hoc.

**2026-12-10: go, with tier 1 locked; decided on 12/10 instead of 12/20**. Section 15 asks for this decision to be recorded here. The only models trained so far are the two gate runs, which enter no estimand.

- **The four go criteria,** from HPC connections 1 and 2 (`pilot_data/hpc_fetch/gw_20261210/`):
  1. **Acceptance.** Checks 1–7 pass on the laptop and on HPC, and the HPC rebuild is byte-identical (check 8).
  2. **Gate, seed 0.** Both runs are within 0.005 Recall@20 of the published values.
     - K = 3: Recall@20 0.18171 and NDCG@20 0.15507 (published 0.1823 and 0.1555), best epoch 680.
     - K = 2: Recall@20 0.17892 and NDCG@20 0.15264 (published 0.1777 and 0.1524), best epoch 720.
  3. **Scorer.** For popularity and for an untrained K = 3 model, in E1 and in E2:
     - on 500 users, the blocked counts and the top-20 lists equal the brute-force ones, and the integer decomposition is exact;
     - the constructed ties at rank 20 follow the fixed key.

     The check that Recall@20 and NDCG@20 over C do not exceed their values over O passes for every user of the untrained model. It runs again for each trained checkpoint when that checkpoint is scored.
  4. **Timing, on an L40S.**
     - One E2 epoch takes 29.9 s for MF, 63.7 s for K = 2 and 78.9 s for K = 3. An E1 epoch takes less than 1 s after the first.
     - A validation pass takes about 1 s, and scoring all queries in E2 takes 38 s.
     - With every job at the 1,000-epoch cap, tier 1 needs 250 GPU-hours: 65 hours on four GPUs, 10.4 days on one (`scripts/project_gowalla_timing.py`). This includes an allowance of 10 s per 20 epochs for saving, which was not measured.
     - The jobs of connection 1 ran on four L40S GPUs at the same time. The A100 was not timed.
- **One correction in the scorer, before any run.** `score_gowalla.py` stopped with an error when it scored a trained K = 0 checkpoint. One line was changed; no score changes. The toy tests now cover E1 and E2 with K = 0, 2 and 3 and recompute the validation metric and the scorer's Recall@20 and NDCG@20 over O straight from the pairs. Criterion 3 is checked again on HPC with the corrected version, and the E1 and E2 arrays start only if it passes.
- **Continuation and analysis on HPC.** Each array is submitted again behind itself, so a run cut off by a wall-time limit or a node failure continues without another connection. The prespecified analysis runs on HPC after the last array, instead of on the laptop; its output is not opened before the fetch.
- **What moves.** The runs start at HPC connection 3, right after this entry, instead of on 12/20. The tiers, the inclusion rule and its date (every run complete by 1/7) are unchanged.
- **The WN18RR cut.** Section 15 has this cut drafted while the runs go, before any Gowalla result exists. The runs are now expected to take days instead of two weeks. The order is kept in this form: no E1 or E2 output, training logs included, is fetched or opened before the draft of the cut is finished and dated.

## 14. Corrections and clarifications added after the results

None yet.

## 15. Timeline, go/no-go and inclusion

| When | Step |
|---|---|
| 12/08 (planned: by 12/10) | the authors took Section 12; the design is fixed |
| 12/10–12/15 | target build and checks (laptop CPU, announced); trainer, scorer and analysis code; unit tests on toy graphs |
| about 12/15, HPC connection 1 | deploy; rebuild the target; end-to-end timing (Section 10); the two gate runs; scorer checks (below) |
| about 12/19, connection 2 | fetch |
| 12/20 | go/no-go (the authors) |
| 12/20, connection 3 | submit the E1 and E2 arrays |
| 12/20–1/3 | runs; continuation jobs where wall-time limits require them (one connection each) |
| by 1/3 | final fetch |
| 1/3–1/7 | analysis, records and summaries; review of results |
| 12/20–1/3, if go | prepare the shortened WN18RR part of Section 5 while the runs go. Section 5 now runs from page 5 to page 7. Subsection 5.4 (the NBFNet deployment test and leakage) and other detail move to the appendix; the caveats stay in the body. This cut is drafted before any Gowalla result exists, so it cannot depend on one. |
| 1/7–1/13 | manuscript: insert Gowalla into Section 5 and the appendix; tags, checks and page fit. The body has about 0.17 page spare, so Gowalla's space comes from the cut above. |
| 1/14 and 1/22 | abstract, then full paper |

**Go criteria on 12/20 (all must hold):**

1. Every acceptance check passes, on the laptop and on HPC.
2. Both gate runs are within 0.005 Recall@20 of the published values.
3. The scorer checks pass:
   - blocked counts and top-20 lists equal a brute-force computation on 500 users, for random-init checkpoints and for popularity, whose scores tie massively;
   - a constructed case with an exact tie at rank 20 is ordered by the fixed tie key (Section 4);
   - the integer decomposition is exact;
   - for every scored checkpoint and every user, Recall@20 and NDCG@20 over C do not exceed their values over O.
4. **The end-to-end timings fit.** The three measurements of Section 10 project the locked tier to finish by 1/3, with every job at the 1,000-epoch cap. The projection uses the number of GPUs HPC is actually giving at the time, not the nominal 8.

**Tiers.** E1 runs every model and seed in every tier; it is cheap.

| Tier | E2 |
|---|---|
| 1 (as designed) | popularity, MF, K = 2, K = 3; seeds 0–4 |
| 2 | the same models; seeds 0–2 |

**Go/no-go.**
- On 12/20 the highest tier that meets criterion 4 is locked and recorded in Section 13 as a dated decision.
- If neither tier meets it, or criteria 1–3 fail, the answer is no-go. Gowalla then goes to a later version, and the submission goes without a second domain.
- **There is no third tier.** Taking MF out of E2 would save only about a fifth of tier 2's E2 time (128 of about 681 laptop-seconds per epoch across the three models; Section 10). It would also leave E2 with one model family besides popularity, and that comparison is too thin to be worth the page.

**Inclusion.**
- The Gowalla result enters the submission if every run of the locked tier is complete by 1/7, whatever the runs show.
- If any run is missing, Gowalla does not enter, and the experiment continues for a later version. A run that fails for a technical reason is rerun, but it still has to finish by 1/7.
- No comparison is assembled from whichever runs happened to finish.
