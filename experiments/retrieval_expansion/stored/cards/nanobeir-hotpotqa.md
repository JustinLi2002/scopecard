# Scope card: NanoHotpotQA

> Comparisons on NanoHotpotQA license claims about the queries it can evaluate, which leave out 99.3% of the 7,405 test queries of BEIR HotpotQA. Each query is ranked against 5,090 of the 5,233,329 documents of the full collection, which leaves out 99.9% of them. Within each evaluated query, 99.9607% to 99.9607% of the 5,090 documents are unjudged and count as non-relevant. Caution: All 5,090 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

## Warnings

- All 5,090 kept documents lack the title that BEIR's evaluation puts before the text, so a system reads other input here than on the full collection.

- **Task:** query_level
- **Universe:** BEIR HotpotQA BeIR/hotpotqa@a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b, BeIR/hotpotqa-qrels@b15429e9244c8ec966985d7778427c3b1543b314 (test)
- **W is a share of:** the 7,405 test queries of BEIR HotpotQA
- **Definitions:** Universe = the evaluation queries of the full collection with at least one document judged relevant, and all its documents. Release = the queries and documents of NanoBEIR. Two excluded shares are given: W for the queries, and one for the documents (exclusion.documents.W). The candidates of a query are the documents not judged relevant for it, without one that has the query's own id, which BEIR's evaluation never returns. The depth of a query is its number of documents judged relevant. NanoBEIR is scored with top-k metrics such as nDCG@10, which are not linear in the candidate mix, so no break-even is given for a difference measured on it. Its author describes the selection as 50 random queries per collection and up to 200 negatives per query, found with BM25 and gte-large (Câmara 2024). This audit does not check that.
- **Tool:** scopecard 0.0.2 (schema scopecard/0.3)
- **Universe fingerprint:** `sha256:801c338cfa085065f541e3b7ba8cf3bfbefabe9ebe080e1d37c8066bb8387f19`
- **Candidates:** the queries of the release; for each of them, every document of the release (excluded units cannot be evaluated). NanoBEIR is evaluated by ranking all of its own documents for each of its own queries, so a query or document of the full collection that is absent from the release is never evaluated.

## Mapping

5140 of 5140 release ids mapped; 0 unmapped; 0 ids stand for more than one universe unit.

## Exclusion

Queries: 7,355 of 7,405 excluded, **W = 0.9932**.
Documents: 5,228,239 of 5,233,329 excluded, **W = 0.9990**.
Per query, on the universe under the benchmark's protocol: mean W_q = **0.9990** over 50 queries (from 0.9990 to 0.9990, median 0.9990); 0 have no excluded candidate.
Within the 50 evaluated queries: 2 to 2 judged documents each (median 2); unjudged share of the 5,090 documents 0.999607 to 0.999607. Judgments by grade: 1: 100.

## Texts and judgments

- **Documents:** 5,090 compared with the text that BEIR evaluates (title, then text): 0 equal, 5,090 without the title, 0 with garbled characters corrected, 0 different in another way.
- **Queries:** 50 of 50 have the same text and 50 the same judgments; 0 documents judged relevant for them are left out.
