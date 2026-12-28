# Scope card: NanoTouche2020

> Comparisons on NanoTouche2020 license claims about the queries it can evaluate, which leave out 0.0% of the 49 test queries of BEIR Touché-2020. Each query is ranked against 5,745 of the 382,545 documents of the full collection, which leaves out 98.5% of them. Within each evaluated query, 99.4430% to 99.8956% of the 5,745 documents are unjudged and count as non-relevant. Caution: All 5,745 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 5,745 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR Touché-2020 BeIR/webis-touche2020@7ebed360c2743a0024cb96a404eb89e27c931ebc, BeIR/webis-touche2020-qrels@dea3c4c7339f61c3e1abc42b9bdbf337b115aa97 (test)
- **W is a share of:** the 49 test queries of BEIR Touché-2020
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:1f8aa3b51f08680ed352e09a984dd7aa466bd7de458de302ba3513e522e041c0`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5794 of 5794 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 0 of 49 excluded, **W = 0.0000**.
Documents: 376,800 of 382,545 excluded, **W = 0.9850**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9850** over 49 queries (from 0.9850 to 0.9851, median 0.9850); 0 have no excluded candidate.
Within the 49 evaluated queries: 6 to 32 judged documents each (median 19); unjudged share of the 5,745 documents 0.994430 to 0.998956. Judgments by grade: 1: 932.

## Texts and judgments

- **Documents:** 5,745 compared with the text that BEIR evaluates (title, then text): 0 equal, 5,745 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 49 of 49 have the same text and 49 the same judgments; 0 documents judged relevant for them are left out.
