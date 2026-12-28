# Design: subsampled retrieval benchmarks and extensions of the graph experiments

Status: written 2026-12-21, locked 2026-12-22 for the retrieval study (Section 10), before any retrieval score was computed.
Seen before the lock: file metadata, the audit in Section 2, a timing run, and for each model a check on three made-up
questions. Section 9 is a plan; it is locked separately before its first run. Later changes are logged in Section 11.

## 1. Question

NanoBEIR is a family of 13 small retrieval benchmarks cut from BEIR. Each keeps 50 queries and at most about
6,000 documents. Practitioners use its mean nDCG@10 to compare embedding models quickly, and the Sentence Transformers
library ships an evaluator for it. The authors do not say how the documents were chosen. The full BEIR corpora and
their relevance judgements are public, so what NanoBEIR leaves out can be measured without new labels.

1. How large is the excluded share, for documents and for queries, can the selection rule be recovered, and what else does
   the release change?
2. For pairs of current embedding models, how much does the gap change when the excluded documents are admitted,
   and how much when the excluded queries are admitted?
3. How often would a minimum-gain decision made on NanoBEIR be reversed on full BEIR?
4. Do separate rank histograms settle the winner and the direction of the gap change? (Bands fixed earlier on WN18RR.)
5. How much of the full corpus must be scored to recover the full-corpus gap?

Prior work (relevant sections read 2026-12-21; read each in full before citing it):
- Rank agreement is known. HAKARI-Bench (arXiv 2606.22778, Section 5.6): Spearman 0.973 between NanoBEIR and BEIR over 19 models,
  with a noise estimate of about 2 points for its own small sets. arXiv 2610.14730 (Section 3.4.5): 0.933 and 0.817 for two
  groups of nine models. Neither measures paired gaps, their intervals, or documents and queries separately.
- Pooled corpora are known. Froebe et al. (ECIR 2025; read in full 2026-12-22) build reduced corpora from the top 100 to
  1,000 documents of the runs behind the judgements of nine TREC tracks. They report the error of single-system nDCG@10 and
  the correlation of system orders (tau-AP 0.83 to 0.99 at depth 100 for systems outside the pool); corpora built from BM25
  alone or from random documents are much less reliable. Section 6 differs in three ways: the target is the gap between two
  systems and the decision it supports, the pool comes from two cheap systems rather than from many judged runs, and the
  retained documents are counted exactly.
- Corpus size is known to matter. CoRECT (arXiv 2510.19340v3; read in full 2026-12-22) scales MS MARCO v2 from 10,000 to
  100 million passages with fixed queries and 100 hard negatives per query kept at every size. Recall@100 of four encoders
  falls by 29 to 40 points and their order changes; nDCG@10 stays stable, because the hard negatives are always present.
  Whether NanoBEIR kept such hard negatives, and for which systems, is what the audit and the coverage table below ask.
- Correcting pooled scores is known. Dinzinger et al. (ICTIR 2026, doi 10.1145/3805713.3820404; read in full 2026-12-21)
  model the scores of unscored documents and move estimates closer to the full corpus, most clearly at deep cut-offs. They
  report averages over three encoders, not gaps between systems. Included as a comparison in Section 6.

## 2. Data and audit

Universe: the 13 BEIR corpora and their test queries (`BeIR/<name>` on Hugging Face, revisions pinned).
Retained documents O and queries Q_O: `zeta-alpha-ai/Nano<Name>` (revisions pinned, last modified 2024-09-10). The copy that the
Sentence Transformers evaluator loads (`sentence-transformers/NanoBEIR-en`, revision beb106fb) has the same document ids, queries
and judgements in all 13 sets (checked 2026-12-22).

| Dataset | Nano docs | Full docs | Excluded share | BEIR test queries |
| --- | ---: | ---: | ---: | ---: |
| MSMARCO (dev) | 5,043 | 8,841,823 | 0.9994 | 6,980 |
| NQ | 5,035 | 2,681,468 | 0.9981 | 3,452 |
| HotpotQA | 5,090 | 5,233,329 | 0.9990 | 7,405 |
| FEVER | 4,996 | 5,416,568 | 0.9991 | 6,666 |
| Climate-FEVER | 3,408 | 5,416,593 | 0.9994 | 1,535 |
| DBpedia | 6,045 | 4,635,922 | 0.9987 | 400 |
| FiQA | 4,598 | 57,638 | 0.9202 | 648 |
| NFCorpus | 2,953 | 3,633 | 0.1872 | 323 |
| Quora | 5,046 | 522,931 | 0.9904 | 10,000 |
| SCIDOCS | 2,210 | 25,657 | 0.9139 | 1,000 |
| ArguAna | 3,635 | 8,674 | 0.5809 | 1,406 |
| SciFact | 2,919 | 5,183 | 0.4368 | 300 |
| Touche-2020 | 5,745 | 382,545 | 0.9850 | 49 |

NanoBEIR keeps 50 queries per set (49 for Touche-2020), 649 of 40,164.

Audit, finished 2026-12-22 before any score (`prepare.py`; no labels beyond the released judgements):
- Every Nano document and query exists in BEIR. Query texts and judgements agree for all 649 queries, and every document
  judged relevant for them was kept, so the positives are the same on O and on the full corpus.
- Titles are missing. BEIR documents have titles in ten of the 13 sets, and BEIR and MTEB put the title before the body.
  NanoBEIR's text leaves out every one: all documents of FEVER, Climate-FEVER, NQ, HotpotQA, DBpedia, NFCorpus, SCIDOCS,
  SciFact and Touche-2020, and the 1,189 of 3,635 in ArguAna that have one.
- 1,129 of the 5,043 MSMARCO documents differ from BEIR. In the ones inspected, BEIR has garbled characters (UTF-8 read as
  Latin-1) and NanoBEIR has them repaired. The data job counts how many of the differences this explains.
- A query can itself be a document (same id). BEIR's evaluation code never counts such a document, and MTEB applies the same
  rule to ArguAna; the NanoBEIR evaluator of Sentence Transformers keeps it, by its own code comment. In NanoArguAna this
  holds for 20 of the 50 queries.
- The 13 data cards, the card of the evaluator's copy and the evaluator's code mention neither titles nor repairs.
Still to come, from the BM25 run: a diagnosis of the unpublished selection. O is compared with a uniform sample and with the
BM25 top 10, 100, 1,000 and 10,000 of the Nano queries. We report the best simple rule found, or none.

## 3. Models (fixed before any score is seen)

Selection rule: open weights, a public retrieval card with stated query and passage prefixes, one model per family and
size, released 2022-2025, spread over 110M to 8B parameters. No model is added or dropped after a score is seen.

| Model | Parameters | License |
| --- | ---: | --- |
| BM25 (`bm25s`, default parameters) | n/a | n/a |
| all-mpnet-base-v2 | 109M | Apache 2.0 |
| e5-base-v2, e5-large-v2 | 109M, 335M | MIT |
| bge-base-en-v1.5, bge-large-en-v1.5 | 109M, 335M | MIT |
| bge-m3 (dense vectors only) | 568M | MIT |
| gte-base-en-v1.5, gte-large-en-v1.5 | 137M, 434M | Apache 2.0 |
| nomic-embed-text-v1.5 | 137M | Apache 2.0 |
| snowflake-arctic-embed-l-v2.0 | 568M | Apache 2.0 |
| mxbai-embed-large-v1 | 335M | Apache 2.0 |
| Qwen3-Embedding-0.6B, 4B, 8B | 0.6B, 4.0B, 7.6B | Apache 2.0 |
| e5-mistral-7b-instruct | 7.1B | MIT |

16 systems, 120 pairs. (jina-embeddings-v3 was replaced before any run: it needs code from its model repository.)

Fixed settings: pinned revisions; each card's default query prefix for every dataset (Qwen3 and e5-mistral: the
web-search instruction); at most 512 tokens or the card maximum if smaller; fp16 for encoders and bf16 for the
four decoder models; cosine similarity. Document text is the BEIR title and body joined as in MTEB, for O and U alike;
only the as-released score (Section 5) uses NanoBEIR's own text.

Gate before the full runs: our nDCG@10 on the full SciFact, NFCorpus, ArguAna and FiQA test sets within one point of
the published MTEB value (`published_mteb.json`; gte-large from its model card), for every value published there. Instruction
models use the published task instructions in the gate only. A larger difference stops that model until explained.

## 4. Scoring

- Exact search over the full corpus in shards whose results merge exactly. For each Nano query, relevant document and
  system we store the number of non-relevant documents above it in O and in the excluded documents U, with equal scores
  broken by document id as in trec_eval; the top 1,000 documents; and the scores of the listed documents and the uniform
  sample of Section 6. For every other query we store the top 20.
- BEIR's rules apply to O and to the full corpus alike. A document whose id equals the query's id is never a candidate, in any
  dataset. Documents judged relevant that cannot be returned (not in the corpus, or the query's own document) stay in the
  ideal ranking and in recall, so a query with nothing to find scores zero (five ArguAna queries have a judged document that is
  not in the corpus).
- FEVER and Climate-FEVER are encoded once. Their corpora differ in fewer than 100 documents, and each dataset is scored on its
  own corpus only.
- BM25 returns equal scores in arbitrary order. We resolve them by document id over the whole corpus, as for the other systems.
- Queries: the 649 Nano queries on O and on the full corpus; all BEIR test queries on the full corpus only.
- Relevance grades come from BEIR for O and the full corpus alike. MSMARCO uses the dev queries.
- The score as released is computed separately: NanoBEIR's own text, binary judgements, nothing removed from the candidates,
  and the tie rule of the Sentence Transformers evaluator. Our code matched that evaluator exactly on synthetic data; for two
  systems it is also compared with the evaluator itself on its default copy of the data (`official.py`).
- Unjudged documents count as non-relevant, as in the BEIR protocol. The target is BEIR's own evaluation, not true
  relevance. Section 8 records this limit.

## 5. Estimands and decision rules

Metric: nDCG@10 (primary), MRR@10 and Recall@10 (secondary), on a 0-100 scale. Every system-level value is the unweighted
mean of the 13 dataset means, as NanoBEIR reports it.

For each pair:
- Delta_R: NanoBEIR as released, the number users see. Protocol effect D_pro = Delta_O - Delta_R (text without titles, binary
  grades, a query's own document), so that it is not mistaken for a document effect.
- Delta_O: Nano queries, Nano documents, BEIR's text, grades and candidate rule.
- Delta_C: Nano queries, full corpus. Document effect D_doc = Delta_C - Delta_O (paired by query).
- Delta_F: all test queries, full corpus. Query effect D_query = Delta_F - Delta_C. Both query sets are fixed, so this is
  exact. For scale, we report how often a random subset of as many queries per dataset misses Delta_F by at least as much.

Primary family: D_doc for nDCG@10 over all 120 pairs. Simultaneous 95% intervals from a max-|t| bootstrap with 10,000
draws, resampling queries within datasets. A gap change is resolved when its interval excludes zero; an order change
needs both gaps resolved with opposite signs. D_pro gets its own simultaneous intervals and is secondary; its two parts, text
and candidates first and graded judgements second, are descriptive, and so are per-dataset results. Recall@100 is secondary
and exists for the document effect only, since other queries keep their top 20.

Decisions: for minimum gains of 0.5, 1 and 2 points, count pairs where the gap on NanoBEIR (as released, and under BEIR's
rules) meets the minimum and Delta_F does not, and the reverse; also the model chosen as best on Nano against the best on
full BEIR, and the largest gap on NanoBEIR whose order is opposite on full BEIR.

Mechanism (descriptive): for each system, the share of its own top 10 and top 100 non-relevant documents on the full corpus
that O keeps, next to its change in score. A selection built from one retriever would keep that retriever's competitors and
drop those of systems unlike it.

Histograms: reciprocal rank of the first relevant document over the 649 Nano queries, equally weighted as the bounds
require, with a (outrankers in O) and b (outrankers in U). Bands
1, 2, 3-4, 5-8, 9+, fixed before this study. Count pairs whose winner, and whose direction of change, the five-band
summaries determine. This is the third data set for these bands and the first for which they were fixed in advance on
different data.

## 6. Recovering the full-corpus gap from part of the corpus

Evaluated on the stored counts, with the full result as the reference. Each rule defines one reduced corpus per dataset,
shared by its queries and by all systems, as a user would build it:
- pooled: O plus the union over the Nano queries of the top k documents on the full corpus, from BM25 alone or from BM25 and
  bge-base (k = 100, 1,000). Evaluated for the 91 pairs of the 14 systems that did not build a pool;
- uniform: O plus m documents sampled uniformly from the excluded ones (m = 100, 1,000, 10,000; 200 subsamples of one recorded
  sample of 10,000, or that sample itself at m = 10,000), with b = X N_U / m;
- score distribution modelling (Dinzinger et al., ICTIR 2026), reimplemented from the paper as a comparison: per query, a
  normal distribution fitted to the recorded random sample gives the expected number of unscored documents above each
  relevant one. Reported with O alone and with each pool.
Report, for every pair, the absolute error in Delta_C and the share of pairs whose decision at a 1-point minimum agrees
with the full corpus, as a function of the number of documents an expensive model must encode.

## 7. Compute, storage and go/no-go

Unique full-corpus documents: 27.8 million. All 15 dense systems loaded, passed the check on three made-up questions and were
timed on 100,000 MSMARCO passages on one A100 (2026-12-22). Scaled by document length, the full runs need about 353
GPU-hours: 3-4 for each model of 110-137M parameters, 6-10 for each encoder of 300-600M, 19 for Qwen3 0.6B, 71 for Qwen3 4B and
about 102 for each model of 7-8B. They are split into 70 parts of at most about six hours. Downloads go to the cluster only, all
from Hugging Face: BEIR corpora, queries and judgements (8.8 GB), NanoBEIR (31 MB), the evaluator's copy of it (31 MB) and
model weights (about 52 GB).

Order, submitted together: the tests on synthetic data and the data job, which stops everything if a corpus or query set does
not have BEIR's size or if the audit above no longer holds; gate; automatic gate check, which holds any system that misses a
published value by more than one point while the others go on; bge-base and BM25; pools; the other systems, small ones first;
merge and analysis, which runs only when all 16 systems and 13 datasets are complete. NanoBEIR as released is scored on the side.
- Full tier: all systems, all datasets, complete by 2027-01-06.
- Fallback (decided on 2027-01-03 from completion status only, never from scores): drop the two models of 7-8B.
- If the fallback is not complete by 2027-01-08, the study is reported on the datasets with fewer than one million
  documents, and stated as such.

## 8. Limits stated in advance

Unjudged relevant documents can rank above judged ones on the full corpus, so gap changes include missing judgements as
well as harder candidates. Several systems were trained on BEIR source data (MSMARCO, NQ, HotpotQA, FEVER); the
question here is about evaluation sets, and this is reported per dataset. Fifty queries per dataset limit the precision
of single-dataset results.

## 9. Additions to the two graph experiments (post hoc, labelled as such)

Both experiments already have results. These runs widen the model set and are analysed with the existing rules.
Priority: the retrieval study first, then Gowalla, then WN18RR if GPU slots are free.

- Gowalla. All current models are depths of one LightGCN implementation plus popularity. Add two of other kinds, both
  with published Recall@20 on the LightGCN release (29,858 users, 40,981 locations), so our runs can be checked:
  - SimpleX (Mao et al. 2021): user-history aggregation with a cosine contrastive loss, no graph propagation. Published
    0.1872; official RecZoo configuration for this release (`SimpleX_gowalla_m1`). Five seeds in E1 and E2.
  - BSPM-EM (Choi et al. 2023): a training-free graph filter. Published 0.1920, with the paper's Gowalla settings. It is
    deterministic, so one run each in E1 and E2.
  First check that the RecZoo release files equal ours. Gate: E1 Recall@20 within 0.003 of the published value.
  A timing run of SimpleX (2,000 negatives per positive) decides whether five E2 seeds fit before 2027-01-08.
  XSimGCL and DirectAU were considered: XSimGCL's paper has no Gowalla result, and DirectAU uses its own random split,
  so neither can be checked against a published value on this release.
- WN18RR. NBFNet trained on the declared target (E2), five seeds, official configuration unchanged, scored like the
  five embedding models (21 pairs instead of 15). This would reverse the scope reduction of 2026-10-19 (Section 13,
  item 1 of MEASURED_C_DESIGN.md). Estimated 50-56 GPU-hours per run. Start only after the retrieval and Gowalla jobs
  are submitted, and only if it can finish by 2027-01-08; otherwise the deployment test stands and the cost is stated.

## 10. Lock

`RETRIEVAL_EXPANSION_LOCK.md` records the SHA-256 of this file and of every file in `retrieval_expansion/` that the jobs use. Both
documents travel to the cluster with the code, so their arrival there predates the first score.

## 11. Deviations

The rest of this file is as locked. The locked version is kept in `retrieval_expansion/locked_20261222/DESIGN.md`.

1. **e5-mistral, 2026-12-22: the end-of-sequence token is restored.** The configuration of this system asks for `</s>` after every text
   (`add_eos_token`), and the model takes its vector from the last token. Transformers 5.27 ignores the setting, so the locked programs
   loaded the system without the token. The gate held it: its scores were 11.81 to 29.90 where the published values are 38.58 to 76.42. A
   check of 19,261 texts found the token missing from every one of them, and present in every one after the repair. The token ids of
   the other 14 dense systems equal those their own files ask for, except for three texts each in bge-m3 and arctic-l, which lose an empty
   token before the last one. The repair is a wrapper (`retrieval_expansion/held/repair.py`); the locked programs are unchanged. The gate,
   the runs on NanoBEIR as released and all full runs of this system use it. Its first as-released scores, made without the token,
   are set aside. The fault was found from the gate alone, before any score of the study was read.
2. **Correction, 2026-12-22, about 19:30 (Central): the selection of the documents is described in public.** Section 1 says that the authors do not say
   how the documents were chosen, and Section 2 calls the selection unpublished. That is wrong. A blog post by Arthur Câmara of Zeta Alpha
   (12 September 2024, updated 19 November 2024, on the Zeta-Alpha-E5-Mistral model) says that each set has "50 queries, randomly sampled from the full
   collection and up to 200 negative documents per query", and that BM25 (Pyserini) and gte-large-en-v1.5 were used to sample them. The data cards, the
   collection page and the evaluator do not repeat this, and the post does not mention the missing titles or the repaired text. It was found
   after the jobs had been submitted. By then only the gate scores on four full collections and the as-released scores of all-mpnet-base-v2 and
   bge-base-en-v1.5 (the evaluator check) had been read. No score of any system on O under BEIR's rules, no change from O to the full corpus and no part of the
   selection diagnosis had been read.
3. **Added analysis, fixed at the same time, before any of those results was read.** BM25 and gte-large are two of the 16 systems, so NanoBEIR's documents were
   chosen with two of the systems that it compares. Adding non-relevant documents can lower nDCG@10 but never raise it, and it changes nothing for a
   system whose ten strongest competitors for each query were kept. NanoBEIR may therefore measure these two closely and flatter the others.
   - *Check of the stated rule.* For k = 10, 20, 50, 100, 200, 500 and 1,000: the share of each system's own top k non-relevant documents on the full corpus that
     O keeps, and O without its judged documents against the union of the top k lists of BM25, of gte-large and of both. The best match is reported.
   - *The builders' contrast.* The change in nDCG@10 from O to the full corpus, averaged over the two builders, minus its average over the other 14 systems, with a 95%
     bootstrap interval over queries (the resampling of Section 5), and for each builder alone. Expectation: positive. From the released scores to
     all of BEIR the same contrast is descriptive.
   - The primary family stays as it is, all 120 pairs. Its counts are also given for the 91 pairs without a builder, the 28 with one and the pair of both.
   - Limits: our BM25 is not Pyserini's, and we read at most 512 tokens with gte-large, so our lists only approximate the builders' own.
   Code: `retrieval_expansion/added/builders.py`, run after the final job on its merged files. The locked programs are unchanged.
4. **The parts of a system may differ in the scores of the relevant documents, 2026-12-25. Written before any result of the final analysis was unpacked.**
   Every part of a system encodes the queries and their relevant documents again. The locked merge asks that the scores of the relevant documents be the
   same bits in all parts, and the final job (5240841) stopped there: at the first difference, 19 of 148 scores were not equal between two parts, by at most 0.0014
   in cosine. The parts had run on A100 and L40S cards, whichever came free. No count is affected, because every part compared its documents with its own
   scores of the relevant documents. The rule from now on:
   - The counts of the parts are added, and the top lists are merged by score, as locked.
   - Where Section 6 compares a stored document score with the score of a relevant document, the latter comes from the part that scored the document. The order
     among the relevant documents of one query comes from the first part.
   - The analysis runs only if, for every system and data set, the spread of these scores over the parts is at most 0.005 for the median document and at most 0.05
     for every document. Other weights, tokens or prefixes in one part would move most documents by more.
   - Reported with the results: the spread within and between the two kinds of card, and nDCG@10 of the Nano queries on the full corpus by two routes, from the
     counts and from the merged top lists. The analysis uses the counts, as locked.
   Code: `retrieval_expansion/added/merge_parts.py`, a wrapper around the locked programs, which are unchanged. With parts from one kind of card it returns the same
   merged files and the same results as they do, bit for bit (`added/test_merge_parts.py`).

## 12. Not planned, with reasons

- New relevance labels for the excluded TREC topics: mixing model-made labels into the target would replace one
  uncertainty with another. The excluded BEIR queries already have human judgements.
- A user study of ScopeCard: it needs recruitment and an ethics review that do not fit before the deadline.
- Dozens of new cards: the 13 NanoBEIR cards are added; quality of each card matters more than the number.
- Larger image galleries: gallery scaling is already studied by others, and the retrieval study answers the same
  question with public judgements.

## 13. Where results are reported

Main text, whatever they show: the NanoBEIR audit (excluded shares, titles, repaired text, own documents, selection), the primary family
(document effect for nDCG@10 over all 120 pairs) with the decision counts, and the budget needed to recover the full-corpus gap.

Appendix: COCO, the per-dataset retrieval results, MRR@10 and Recall@10, the WN18RR sensitivity analyses beyond the
one reversal, and the Gowalla nearby-candidate and retuning checks. The query effect and the added graph models get
main-text space according to how much they tell the reader. Every appendix result that bears on a main claim is named in the main
text with its number, including results that weaken it.
