# Scope card: NanoClimateFEVER

> Comparisons on NanoClimateFEVER license claims about the queries it can evaluate, which leave out 96.7% of the 1,535 test queries of BEIR Climate-FEVER. Each query is ranked against 3,408 of the 5,416,593 documents of the full collection, which leaves out 99.9% of them. Within each evaluated query, 99.8533% to 99.9707% of the 3,408 documents are unjudged and count as non-relevant. Caution: All 3,408 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 3,408 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR Climate-FEVER BeIR/climate-fever@d4edc15f76aef202e29b730b4d6801a7dd70df01, BeIR/climate-fever-qrels@ca2c7ed51cf8b40c10c23a099a27eceb3678156b (test)
- **W is a share of:** the 1,535 test queries of BEIR Climate-FEVER
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:0b5e6f080731a51270762ba6bfbab2e85ed34e34abc3c9033c4b8d5f72cb8c78`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

3458 of 3458 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 1,485 of 1,535 excluded, **W = 0.9674**.
Documents: 5,413,185 of 5,416,593 excluded, **W = 0.9994**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9994** over 50 queries (from 0.9994 to 0.9994, median 0.9994); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 5 judged documents each (median 3); unjudged share of the 3,408 documents 0.998533 to 0.999707. Judgments by grade: 1: 148.

## Texts and judgments

- **Documents:** 3,408 compared with the text that BEIR evaluates (title, then text): 0 equal, 3,408 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
- **Shared ids:** 1,015 of the 1,535 queries of the full collection have the id of a document. 36 of them are kept, 1 together with that document, which has the query's text in 0 cases. None of these documents is judged relevant for the query.
