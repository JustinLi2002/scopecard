# Source of published_pair.tsv

nDCG@10 (x 100) of e5-mistral-7b-instruct (base) and Zeta-Alpha-E5-Mistral (tuned). Read on 2026-12-22, nothing computed by us.

- `nano_*`: table in Arthur Câmara, "Fine-tuning an LLM for State-of-the-Art retrieval: Zeta Alpha's top-10 submission to the MTEB benchmark",
  Zeta Alpha blog, 12 September 2024 (updated 19 November 2024),
  https://www.zeta-alpha.com/post/fine-tuning-an-llm-for-state-of-the-art-retrieval-zeta-alpha-s-top-10-submission-to-the-the-mteb-be.
  Its last row gives averages of 65.3 and 68.6 (+3.3).
- `full_*`: `ndcg_at_10` in the `model-index` of the two model cards on Hugging Face (`intfloat/e5-mistral-7b-instruct`,
  `zeta-alpha-ai/Zeta-Alpha-E5-Mistral`), test split, dev split for MSMARCO.
