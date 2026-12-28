# Source of published_models.tsv

Mean nDCG@10 (x 100) of 18 public embedding models on BEIR and on NanoBEIR. Copied on 2026-12-22 from Extended Data Table 5 of
Lyu, Tang, Chen, Jin and Lian, "Self-improving data synthesis can scale embedding-model adaptation across domains and tasks",
arXiv:2610.14730v3 (30 October 2026). Nothing in the table was computed by us.

- NanoBEIR: MTEB's implementation, 13 tasks, 649 queries, unweighted mean over the tasks (their Section 3.4.5).
- BEIR: "suite-level mean". The paper does not say which collections the mean covers.
- The paper reports Spearman 0.933 (encoders) and 0.817 (decoders). `paper_numbers.py` recomputes both from the table.
