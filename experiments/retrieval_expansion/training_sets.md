# Source of training_sets.tsv

Which of four training sets the developers of the 15 embedding models name as fine-tuning data: MS MARCO, Natural Questions, HotpotQA and
FEVER. NanoBEIR draws the queries of four collections from the development or test part of the same four sets. Read on 2026-12-22 in the
papers (all in full), the model cards at the pinned revisions, the announcement of mxbai-embed-large-v1 and the training page that the BGE
cards link. A 0 means "not named", not "not used".

- Quora is left out: all-mpnet-base-v2 and e5-mistral name it for fine-tuning, nomic-embed-text only for pre-training, and the card of the
  GTE models refers to an earlier paper that names it while their own paper does not list it.
- Pre-training data are left out as well. The GTE papers list the DBPedia and argument collections of BEIR among them.
- The counts enter the paper through `paper_numbers.py` (`training_sets`).
