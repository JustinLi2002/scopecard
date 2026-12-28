# Source of published_full13.tsv

nDCG@10 (x 100) on full BEIR collections, copied on 2026-12-23 from the `model-index` block of the model cards named in the second column
(huggingface.co/CARD/raw/main/README.md). Nothing in the table was computed by us, except that CQADupStack is the mean over its forums where a card
lists only the forums.

- 14 of the 18 models in `published_models.tsv`. The cards of the three Qwen3 embedding models and of jina-embeddings-v5-text-small give no score per collection.
- The first 13 collections are NanoBEIR's. TREC-COVID and CQADupStack are the other two public BEIR collections in MTEB's retrieval mean.
- What the BEIR mean in `published_models.tsv` covers: for ten of the 14 models it is within 0.1 points of the mean over these 15 collections (at most 0.06). The other four are
  NV-Embed-v2 (63.21 listed, 62.65 here), e5-mistral-7b (57.07, 56.89), gte-Qwen2-7B-instruct (58.86, 60.25) and stella_en_1.5B_v5 (59.31, 61.01).
- So the listed BEIR means include two collections that NanoBEIR does not have. `paper_numbers.py` therefore compares NanoBEIR with the mean over the same 13 collections
  (`published_same13`), once for all 14 models and once for the ten.
