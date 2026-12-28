# Scope card: NanoSciFact

> Comparisons on NanoSciFact license claims about the queries it can evaluate, which leave out 83.3% of the 300 test queries of BEIR SciFact. Each query is ranked against 2,919 of the 5,183 documents of the full collection, which leaves out 43.7% of them. Within each evaluated query, 99.8630% to 99.9657% of the 2,919 documents are unjudged and count as non-relevant. Caution: All 2,919 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 2,919 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR SciFact BeIR/scifact@b3b5335604bf5ee3c4447671af975ea25143d4f5, BeIR/scifact-qrels@2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029 (test)
- **W is a share of:** the 300 test queries of BEIR SciFact
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:ca9215da2b81656b9bd8c805c323616f755658a543ffdc958f378479ea8d226f`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

2969 of 2969 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 250 of 300 excluded, **W = 0.8333**.
Documents: 2,264 of 5,183 excluded, **W = 0.4368**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.4369** over 50 queries (from 0.4369 to 0.4371, median 0.4369); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 4 judged documents each (median 1); unjudged share of the 2,919 documents 0.998630 to 0.999657. Judgments by grade: 1: 56.

## Texts and judgments

- **Documents:** 2,919 compared with the text that BEIR evaluates (title, then text): 0 equal, 2,919 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
