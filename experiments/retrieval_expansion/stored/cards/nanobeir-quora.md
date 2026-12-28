# Scope card: NanoQuoraRetrieval

> Comparisons on NanoQuoraRetrieval license claims about the queries it can evaluate, which leave out 99.5% of the 10,000 test queries of BEIR Quora. Each query is ranked against 5,046 of the 522,931 documents of the full collection, which leaves out 99.0% of them. Within each evaluated query, 99.8811% to 99.9802% of the 5,046 documents are unjudged and count as non-relevant.

- **Task:** query_level
- **Universe:** BEIR Quora BeIR/quora@54934c6ffc800b0928b057f047315b5d1a1d71d8, BeIR/quora-qrels@7906857d63e4b4d41fd16c954c929c3ff3c580d9 (test)
- **W is a share of:** the 10,000 test queries of BEIR Quora
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:c4bdb3f4016972e699a500334d089d2ddda278e3b94165d4c9baee15fe21d34b`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5096 of 5096 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 9,950 of 10,000 excluded, **W = 0.9950**.
Documents: 517,885 of 522,931 excluded, **W = 0.9904**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9904** over 50 queries (from 0.9904 to 0.9904, median 0.9904); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 6 judged documents each (median 1); unjudged share of the 5,046 documents 0.998811 to 0.999802. Judgments by grade: 1: 70.

## Texts and judgments

- **Documents:** 5,046 compared with the text that BEIR evaluates (title, then text): 5,046 equal, 0 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
