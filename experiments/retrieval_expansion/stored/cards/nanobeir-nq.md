# Scope card: NanoNQ

> Comparisons on NanoNQ license claims about the queries it can evaluate, which leave out 98.6% of the 3,452 test queries of BEIR NQ. Each query is ranked against 5,035 of the 2,681,468 documents of the full collection, which leaves out 99.8% of them. Within each evaluated query, 99.9603% to 99.9801% of the 5,035 documents are unjudged and count as non-relevant. Caution: All 5,035 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 5,035 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR NQ BeIR/nq@b7253e6c379163d024ddb1d6948152a91a2e3b46, BeIR/nq-qrels@519acd4e48bb3e5da22b2b888ce36c614f4f2bc9 (test)
- **W is a share of:** the 3,452 test queries of BEIR NQ
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:9632ef41a1313f69b6a9af6647e7d53400ca911e27d22a186a0a5150d32b8e09`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5085 of 5085 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 3,402 of 3,452 excluded, **W = 0.9855**.
Documents: 2,676,433 of 2,681,468 excluded, **W = 0.9981**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9981** over 50 queries (from 0.9981 to 0.9981, median 0.9981); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 2 judged documents each (median 1); unjudged share of the 5,035 documents 0.999603 to 0.999801. Judgments by grade: 1: 57.

## Texts and judgments

- **Documents:** 5,035 compared with the text that BEIR evaluates (title, then text): 0 equal, 5,035 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
