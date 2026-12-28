# Scope card: NanoMSMARCO

> Comparisons on NanoMSMARCO license claims about the queries it can evaluate, which leave out 99.3% of the 6,980 dev queries of BEIR MSMARCO. Each query is ranked against 5,043 of the 8,841,823 documents of the full collection, which leaves out 99.9% of them. Within each evaluated query, 99.9802% to 99.9802% of the 5,043 documents are unjudged and count as non-relevant. Caution: In 1,129 of the 5,043 kept documents, characters that are garbled in BEIR are correct, so a system reads other input here than on the full collection.

## Warnings

- In 1,129 of the 5,043 kept documents, characters that are garbled in BEIR are correct, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR MSMARCO BeIR/msmarco@a918e0d11a77ed33f42f29d98340b655593b96ad, BeIR/msmarco-qrels@253fbf8a3f8d4a0932b63882b5162bedc84779f5 (dev)
- **W is a share of:** the 6,980 dev queries of BEIR MSMARCO
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:da10400847f7171681bea931fa56d1dcfa4aca64307cad12b04bcb829286dee9`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5093 of 5093 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 6,930 of 6,980 excluded, **W = 0.9928**.
Documents: 8,836,780 of 8,841,823 excluded, **W = 0.9994**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9994** over 50 queries (from 0.9994 to 0.9994, median 0.9994); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 1 judged documents each (median 1); unjudged share of the 5,043 documents 0.999802 to 0.999802. Judgments by grade: 1: 50.

## Texts and judgments

- **Documents:** 5,043 compared with the text that BEIR evaluates (title, then text): 3,914 equal, 0 without the title, 1,129 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
- **Shared ids:** 6,980 of the 6,980 queries of the full collection have the id of a document. 50 of them are kept, 0 together with that document, which has the query's text in 0 cases. None of these documents is judged relevant for the query.
