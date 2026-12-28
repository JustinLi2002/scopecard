# Scope card: NanoNFCorpus

> Comparisons on NanoNFCorpus license claims about the queries it can evaluate, which leave out 84.5% of the 323 test queries of BEIR NFCorpus. Each query is ranked against 2,953 of the 3,633 documents of the full collection, which leaves out 18.7% of them. Within each evaluated query, 84.3210% to 99.9661% of the 2,953 documents are unjudged and count as non-relevant. Caution: All 2,953 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 2,953 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR NFCorpus BeIR/nfcorpus@b5026a0e96e8a7ac4f95f482a596389289d46269, BeIR/nfcorpus-qrels@a451b3b26d3ae1358f259c1a3a4dd61fcea35a65 (test)
- **W is a share of:** the 323 test queries of BEIR NFCorpus
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:a1677bc3cc0962bff9cb781a2d8f0786bef99f02dd24ed254bd6c10717293791`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

3003 of 3003 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 273 of 323 excluded, **W = 0.8452**.
Documents: 680 of 3,633 excluded, **W = 0.1872**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.1899** over 50 queries (from 0.1872 to 0.2145, median 0.1884); 0 have no excluded candidate.
Within the 50 evaluated queries: 1 to 463 judged documents each (median 23.5); unjudged share of the 2,953 documents 0.843210 to 0.999661. Judgments by grade: 1: 2518.

## Texts and judgments

- **Documents:** 2,953 compared with the text that BEIR evaluates (title, then text): 0 equal, 2,953 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
