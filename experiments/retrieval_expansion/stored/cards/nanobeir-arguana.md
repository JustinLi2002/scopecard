# Scope card: NanoArguAna

> Comparisons on NanoArguAna license claims about the queries it can evaluate, which leave out 96.4% of the 1,406 test queries of BEIR ArguAna. Each query is ranked against 3,635 of the 8,674 documents of the full collection, which leaves out 58.1% of them. Within each evaluated query, 99.9725% to 99.9725% of the 3,635 documents are unjudged and count as non-relevant. Caution: 1,189 of the 3,635 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection. 20 of the 50 queries are themselves documents of the release. BEIR's evaluation never returns a query's own document. A program that ranks every document of the release can return it.

## Warnings

- 1,189 of the 3,635 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.
- 20 of the 50 queries are themselves documents of the release. BEIR's evaluation never returns a query's own document. A program that ranks every document of the release can return it.

- **Task:** query_level
- **Universe:** BEIR ArguAna BeIR/arguana@9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f, BeIR/arguana-qrels@ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7 (test)
- **W is a share of:** the 1,406 test queries of BEIR ArguAna
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:adb711c3ffb03e3ae476cfbaed0c758470774ab99cacce4dda3c1af21012ffb4`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

3685 of 3685 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 1,356 of 1,406 excluded, **W = 0.9644**.
Documents: 5,039 of 8,674 excluded, **W = 0.5809**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.5810** over 50 queries (from 0.5809 to 0.5811, median 0.5809); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 1 judged documents each (median 1); unjudged share of the 3,635 documents 0.999725 to 0.999725. Judgments by grade: 1: 50.

## Texts and judgments

- **Documents:** 3,635 compared with the text that BEIR evaluates (title, then text): 2,446 equal, 1,189 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
- **Shared ids:** 1,298 of the 1,406 queries of the full collection have the id of a document. 48 of them are kept, 20 together with that document, which has the query's text in 20 cases. None of these documents is judged relevant for the query.
- **Judgments without a document:** 5 judged pairs of the full collection name a document that it does not contain.
