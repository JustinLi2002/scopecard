# Reading notes for the Gowalla additions (2026-12-22)

Both papers read in full (arXiv versions). Table and section numbers are those of the arXiv PDFs.

## SimpleX: Mao et al., CIKM 2021 (arXiv:2109.12613v3)

- Table 2, Gowalla (Recall@20 / NDCG@20): SimpleX 0.1872 / 0.1557, MF-CCL 0.1837 / 0.1493. Their text puts SimpleX 2.3% above LightGCN in Recall@20.
- Section 4.1.3: margin 0.9 on Gowalla, embedding size 64 as in LightGCN, up to 2,000 negatives, batch size 1,024 "by default". The released Gowalla
  configuration uses 256; we use the released one, because the official log that reaches 0.1872 was made with it.
- Equation 3 normalises the attention over real items only. The released code also counts every padded position as exp(0) = 1. We follow the code.
- The released data configuration for Gowalla names one file as validation and test data, so the official run stops on the test file.

## BSPM: Choi et al., SIGIR 2023 (arXiv:2211.09324v2)

- Table 4, Gowalla (Recall@20 / NDCG@20): BSPM-EM 0.1920 / 0.1597, BSPM-LM 0.1901 / 0.1570, GF-CF 0.1849 / 0.1518, SimpleX 0.1872 / 0.1557.
- Section 4.1.2, best configuration on Gowalla: one blurring step with T_b = 1, one sharpening step with T_s = 2.5, k = 1.0, beta = 0.2; Euler for blurring, RK4 for
  sharpening. Chosen "among the test configurations"; no validation split is mentioned.
- The number of singular vectors (448) is only in the README command.
- Section 4.4: the sharpening step raises item coverage and novelty in all three datasets, so BSPM recommends rarer items than its blurring step alone.
  This matters for reading its results on the added locations; we make no claim about causes.
