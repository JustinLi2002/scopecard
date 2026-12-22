# COCO experiment · local execution log

[The lock](COCO_LOCK.md) was written before fetching the images, captions or weights. Its SHA-256 is 61a2ac7bf8435c9340b039b5093fa8d95bec04311f74ba26f741d89efa9c8f24. It supersedes the pointwise-only plan in [COCO_PLAN.md](COCO_PLAN.md). This is a prospective test in a different application after developing the summaries on WN18RR. No public preregistration.

## Population and implementation

- Local Windows, Python 3.14.3, NVIDIA RTX 4070 Laptop GPU (8 GiB). Separate virtual environment using system site packages. PyTorch 2.11.0+cu128 and Transformers 5.27.0 were already installed. Added torchvision 0.26.0+cu128, sentence-transformers 6.3.0 and sentencepiece 0.2.3 in this environment. Four CPU inference threads. No training, no cluster. The GPU is used for encoding, and CPU NumPy computes normalized-vector cosine similarities in blocks of 128 text queries.
- Pinned two test sources and four checkpoint revisions listed in [coco.py](coco.py). Only test files and the indicated checkpoint files were fetched. Both source manifests check the file hashes. The transfer of the Qwen weights paused partway and finished with the hub digest. The original file allowlist missed the official chat_template.jinja. Added it from the same pinned revision **before** running Qwen. No remote Python was imported.
- The two sources matched by cocoid. PIL decoded all 5,000 images. Inspected three image/text matches at indices 0, 2024 and 4999. The common index SHA-256 is cde7b4f87671864b87f0172a32def013f938a9aae2d5ab1b11f03ebe35d8f294. The five captions are from the split annotation file in their original order with whitespace normalized. The five consecutive folds sorted on imgid are this implementation of the protocol. Exact correspondence to legacy VSE++ split files is unverified.
- Each model passed a separate local four-image, twenty-text smoke test before full inference. Images and texts were embedded separately and normalized. No choice of model, prompt or fold based on full scores. CLIP, LAION OpenCLIP (Transformers conversion) and SigLIP 2 used default floating-point weights. Qwen3-VL-Embedding-2B used BF16, the official default instruction and last-token pooling through Sentence Transformers. Similarities use float32 embeddings. Only the paired COCO image counts as relevant for each text query.
- The tokenizer/config loader warned about default CLIP token IDs in a 32k vocabulary during SigLIP initialization. The actual CLIP models' vocabulary size is 49,408. SigLIP 2 used its own Gemma tokenizer (EOS 1, pad 0) with a 256,000-token model vocabulary. For all three models the token IDs for the first 250 texts matched the associated AutoProcessor exactly. The longest captions spanned 53, 53 and 52 tokens, respectively, below the 77, 77 and 64 limits. Longest Qwen raw caption was 54 tokens before chat formatting.
- A CUDA allocator option was unsupported in the first CLIP smoke test. It was removed before full encoding. The four image batches are 64, 24, 48 and 4 (CLIP, OpenCLIP, SigLIP 2 and Qwen). Text batches use min(128, 4 × image batch). Run times include local file verification, weight loading and encoding. They do not measure training costs.

## Interpretation and checks

The finite comparison interval is a range over all numerical assignments consistent with the two sets of histogram counts within bands, independently by model. It does not impose cross-caption or cross-model score constraints and does not represent sampling uncertainty. A first-stage publisher needs enough correspondence to assign a U row to its O band. The bounds are an audit of a release format, not a way to avoid scoring U. The paired bootstrap holds the galleries fixed and treats the five captions of each image as one cluster. It does not claim generalization over newly sampled galleries or training runs.

## Post hoc correction to SigLIP 2 text preprocessing

After the first run, we found that the tokenizer kept uppercase letters. The [amendment](CORRECTION.md) fixes the transformation and comparisons before the rerun. We applied str.lower() only to SigLIP 2 text, then encoded all 25,000 captions again in 57.7 seconds including startup and checks. The original embeddings of the first 128 captions were reproduced exactly with the initial pipeline. For the 3,699 captions already in lowercase, the text embeddings and both rank counts were identical across runs. All image embeddings and the other three models' counts were unchanged. Their estimates are identical. Simultaneous intervals can change because the critical value uses all pairs. The original and corrected analyses share the same data.

The main tables use the corrected counts. Run case_sensitivity.py to compare both sets of six Recall@1 changes using the archived counts. The original full-run seconds and the additional text-only seconds are separate columns in coco_fits.tsv.

## Reproduction

For the offline checks and optional upstream steps see [RANKING.md](../../RANKING.md).
The digest above refers to the anonymized protocol. The copy map records the original digest.

The original images, captions, pretrained weights and embeddings are omitted.
The four stored count files suffice to replay the statistical comparison.
