# NanoBEIR against BEIR

The study compares 16 retrieval systems on NanoBEIR's 13 collections and on the BEIR collections they were cut from. This guide says what the
offline check covers, where each result is stored and how to repeat the runs.

## Offline check

~~~sh
python -m pip install numpy matplotlib
python reproduce.py --tier nanobeir --out replay/nano
~~~

No download, GPU or model is needed. The steps are:

1. **Prespecified analysis.** `analyze.py`, unchanged since the lock, runs again on the per-query scores of the 16 systems: gaps of 120 pairs at four stages, simultaneous
   intervals from 10,000 draws, decisions at three minimum gains, and what separate histograms determine. Its tables must equal the stored ones. The scores are stored in single
   precision, so numbers may differ by up to 0.001 points. Counts and labels must be equal.
2. **Separate implementations.** `added/recheck_results.py` recomputes the same results with code of its own and another random seed. `added/recheck_counts.py` derives nDCG@10, MRR@10
   and Recall@10 of the kept queries again from the numbers of documents above each relevant one. `replay.py` derives the shares of each system's list that NanoBEIR keeps.
   `added/recheck_more.py` covers the numbers that were chosen after the results had been read, and repeats the intervals with 20 other seeds.
3. **Numbers and tables.** The programs that write the numbers of the text and Tables 9 to 16 run again. The tables must be byte-identical. In the number files, decimals may differ by up to
   1e-12, because `sum` rounds the last digit of some decimals differently before Python 3.12.
4. **Scope cards.** The 13 cards are checked by ScopeCard and against counts made with other code. With `pyarrow` installed, every field and the Markdown files are compared.
5. **Figures 2, 3, 4 and 8** are drawn. Other versions of Matplotlib or its fonts change the bytes of a PDF, so a difference there is only reported.

The check starts from stored counts, lists and scores. It does not encode the collections. Two things are taken from the stored tables: Table 14, which needs the scores of further documents, and the
sizes of the pooled lists in Table 16. Their programs are included.

## Four stages

| Letter | Queries | Documents | Text and rules |
| --- | --- | --- | --- |
| R | NanoBEIR's 649 | NanoBEIR's | as released |
| O | NanoBEIR's 649 | NanoBEIR's | BEIR's |
| C | NanoBEIR's 649 | all of BEIR's | BEIR's |
| F | all 40,164 | all of BEIR's | BEIR's |

The change from O to C is the primary comparison. Only the documents differ between the two.

## Where things are

Paths are relative to `experiments/retrieval_expansion/`.

| Subject | Files |
| --- | --- |
| Design, fixed before any score, and later changes (Section 11) | `../RETRIEVAL_EXPANSION_DESIGN.md`, as locked in `locked_20261222/DESIGN.md` |
| Hashes of the design and the programs at that time | `../RETRIEVAL_EXPANSION_LOCK.md` |
| Models, revisions and prefixes | `systems.py` |
| Revisions of BEIR and NanoBEIR | `dataset_revisions.json` |
| Audit of the release, Table 6 | `stored/audit.tsv` from `prepare.py`, `stored/cards/` from `added/cards/nano_cards.py` |
| Per-query scores | `stored/results/queries.npz` |
| Pairs, decisions, histograms, reduced corpora | `stored/results/*.tsv` and `summary.json` from `analyze.py` |
| Which lists the documents come from, Table 16 | `stored/builders/` from `added/builders.py`, `added/selection.py`, `stored/export_lists.npz` |
| Published scores, Table 7 and the introduction | `published_*.tsv`, each with a note on its source |
| Reproduction of published scores before the runs | `stored/gate.txt`, `stored/held_gate.txt`, `held/README.md` |
| Comparison with the evaluator of Sentence Transformers | `official.py`, `checks/evaluator_gaps.py`, `stored/evaluator_gaps.tsv` and `.log` |
| Runs and compute | `stored/runs.tsv`, `stored/accounting.txt` |
| Parts of a system on two kinds of GPU | `added/merge_parts.py`, `stored/results/parts.tsv`, `stored/results/routes.tsv` |
| Numbers of the paper | `paper_numbers.json`, `paper_tables.json`, `paper_more.json`, `added/recheck_more.json` |

The lock lists the programs, two JSON files and the job scripts. The programs and JSON files are here with the same hashes. Paths and node names of the cluster were removed from the job scripts, so theirs differ. `COPY_MAP.tsv` gives the hash of each
original next to that of its copy.

`queries.npz` holds one array per collection, system and value, for example `NanoSciFact/bge-base/ndcg_C`. The letter after the underscore is the stage. Scores are fractions. In arrays of stage F
the kept queries come first. `a` and `b` count the documents above the first relevant one, among the kept documents and among the excluded ones.

`export_lists.npz` describes the top 1,000 documents of each system for every kept query without naming them: which are in NanoBEIR (`kept`), which are judged relevant (`judged`), the best rank of
each of NanoBEIR's unjudged documents (`best_rank`, 0 if none) and the documents above each relevant one (`counts`). It holds no text.

## From the public data

The runs took 335 GPU-hours on A100 and L40S cards, 329 of them on the full collections. The order is `download.py`, `prepare.py`, `encode.py` and `collect.py gate` on four collections,
`bm25_run.py`, `encode.py` for bge-base, `collect.py pools`, `encode.py` for the other systems, `released.py`, `added/merge_parts.py merge` and `analyze`, `added/builders.py`. Each program states its
arguments at the top. The job scripts in `slurm/`, `held/slurm/` and `added/slurm/` show the settings that were used. Replace their paths. Downloads are 8.8 GB for the collections, 31 MB for
NanoBEIR and about 52 GB for the weights.

`python -B test_retrieval.py` checks the whole chain on synthetic collections, on a CPU, without weights. It needs `torch` and `pyarrow`, and `bm25s` for the part on BM25. `added/test_merge_parts.py` needs `torch` and
`pyarrow`, and `added/test_builders.py` only NumPy.
