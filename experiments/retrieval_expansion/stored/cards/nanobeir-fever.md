# Scope card: NanoFEVER

> Comparisons on NanoFEVER license claims about the queries it can evaluate, which leave out 99.2% of the 6,666 test queries of BEIR FEVER. Each query is ranked against 4,996 of the 5,416,568 documents of the full collection, which leaves out 99.9% of them. Within each evaluated query, 99.9400% to 99.9800% of the 4,996 documents are unjudged and count as non-relevant. Caution: All 4,996 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 4,996 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR FEVER BeIR/fever@426aea4d30c65c041f093ae072e25fb5a0e64659, BeIR/fever-qrels@64cd0e4ef9b63a88ac8e69d1133a2f649acd4745 (test)
- **W is a share of:** the 6,666 test queries of BEIR FEVER
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:46e0e53f6d2628a98ea6e5644f065975b2c9eacef3f5a01ffef8c9758e1efbec`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5046 of 5046 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 6,616 of 6,666 excluded, **W = 0.9925**.
Documents: 5,411,572 of 5,416,568 excluded, **W = 0.9991**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9991** over 50 queries (from 0.9991 to 0.9991, median 0.9991); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 3 judged documents each (median 1); unjudged share of the 4,996 documents 0.999400 to 0.999800. Judgments by grade: 1: 57.

## Texts and judgments

- **Documents:** 4,996 compared with the text that BEIR evaluates (title, then text): 0 equal, 4,996 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
- **Shared ids:** 79 of the 6,666 queries of the full collection have the id of a document. 1 of them are kept, 0 together with that document, which has the query's text in 0 cases. None of these documents is judged relevant for the query.
