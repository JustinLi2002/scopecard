# Scope card: NanoFiQA2018

> Comparisons on NanoFiQA2018 license claims about the queries it can evaluate, which leave out 92.3% of the 648 test queries of BEIR FiQA. Each query is ranked against 4,598 of the 57,638 documents of the full collection, which leaves out 92.0% of them. Within each evaluated query, 99.6738% to 99.9783% of the 4,598 documents are unjudged and count as non-relevant.

- **Task:** query_level
- **Universe:** BEIR FiQA BeIR/fiqa@979c07a7cb5ccc6ca009792241fa1250b98055dd, BeIR/fiqa-qrels@252958f2d646e22cab6d0c72dd3f0d5de6d0655a (test)
- **W is a share of:** the 648 test queries of BEIR FiQA
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:cf16aae9a6c2cbfe602c87a7f8dd6cf4ed2744db8e1ed8ac32a075330cefba73`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

4648 of 4648 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 598 of 648 excluded, **W = 0.9228**.
Documents: 53,040 of 57,638 excluded, **W = 0.9202**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9203** over 50 queries (from 0.9202 to 0.9205, median 0.9203); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 15 judged documents each (median 2); unjudged share of the 4,598 documents 0.996738 to 0.999783. Judgments by grade: 1: 123.

## Texts and judgments

- **Documents:** 4,598 compared with the text that BEIR evaluates (title, then text): 4,598 equal, 0 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
- **Shared ids:** 55 of the 648 queries of the full collection have the id of a document. 5 of them are kept, 0 together with that document, which has the query's text in 0 cases. None of these documents is judged relevant for the query.
