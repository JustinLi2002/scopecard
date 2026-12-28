# Scope card: NanoSCIDOCS

> Comparisons on NanoSCIDOCS license claims about the queries it can evaluate, which leave out 95.0% of the 1,000 test queries of BEIR SCIDOCS. Each query is ranked against 2,210 of the 25,657 documents of the full collection, which leaves out 91.4% of them. Within each evaluated query, 99.7738% to 99.8643% of the 2,210 documents are unjudged and count as non-relevant. Caution: All 2,210 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 2,210 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR SCIDOCS BeIR/scidocs@acebceec772628c6679d76d6cff30ad517d17f4e, BeIR/scidocs-qrels@735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc (test)
- **W is a share of:** the 1,000 test queries of BEIR SCIDOCS
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:934e7a950aa17dfe4a1feb7fb5d3cd3ebaa3bbb8fd5234648d046e713d25da56`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

2260 of 2260 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 950 of 1,000 excluded, **W = 0.9500**.
Documents: 23,447 of 25,657 excluded, **W = 0.9139**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9140** over 50 queries (from 0.9140 to 0.9140, median 0.9140); 0 have no excluded candidate.
Within the 50 evaluated queries: 3 to 5 judged documents each (median 5); unjudged share of the 2,210 documents 0.997738 to 0.998643. Judgments by grade: 1: 244.

## Texts and judgments

- **Documents:** 2,210 compared with the text that BEIR evaluates (title, then text): 0 equal, 2,210 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
