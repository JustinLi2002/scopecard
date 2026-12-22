# COCO retrieval · initial plan

Historical note. The following status describes the planning stage. See [locked endpoints](COCO_LOCK.md), [execution](COCO_RUN.md) and [results](results/coco_joint.tsv) for the completed experiment.

**Status.** No dataset, parameters or new dependencies downloaded. No GPU or cluster use. All results are pending. The script has been tested on synthetic vectors, an artificial tar sample, ties, finite sampling and bad inputs. A live loader smoke test is required before analysis.

## Protocol drafted before model scores

The five-fold 1K and complete 5K protocols have precedent in [VSE++ p. 6](https://arxiv.org/pdf/1707.05612) and its [implementation](https://github.com/fartashf/vsepp). Here the five folds are consecutive blocks after sorting the Karpathy test images by imgid. This is a specified implementation of the protocol. Until checked against the actual VSE++ ID files, do not claim their exact order. No selection of folds or checkpoint pairs based on results. This is protocol-level restriction, distinct from a graph construction rule.

* Use the [Karpathy split annotations](https://huggingface.co/datasets/yerevann/coco-karpathy) and the five [COCO WDS test shards](https://huggingface.co/datasets/undefined443/coco-karpathy-wds). Join on cocoid. Verify 5,000 unique test images, caption correspondence and five captions per image after taking the first five in annotation order. Abort on mismatches. This checks two metadata sources but cannot independently validate image content. Inspect a sample of image-to-caption matches before interpretation.
* One specified target image for each of 25,000 text queries. Gallery size 1,000 versus 5,000 includes that image. Competitor sizes are 999 and 4,999. The four other folds therefore exclude 4,000/4,999 of competitors on each query. This need not be the only semantically relevant image. Do not claim perfect relevance labels or representativeness of all multimodal applications.
* Use four frozen models with revisions in [coco.py](coco.py). [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [LAION OpenCLIP](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K), [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) and [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B). Use their local processors and normalized vectors. The OpenCLIP run uses the Transformers conversion, not the native OpenCLIP loader. No prompt search or model tuning. Check tokenizer length, preprocessing, Qwen defaults, model versions and whether any prompts are added at smoke time. Keep the same matrices on both sets and break exact score ties by lower numeric cocoid.
* Primary metric Recall@1, secondary Recall@5, Recall@10, MRR and AUC. All six signed model pairs. Report O, full C and expected uniform R on 999 competitors under sampling without replacement. Compare O−C, O−R and R−C. The uniform reference targets expected per-query scores. It does not simulate the joint variation from drawing five disjoint folds. Use 2,000 paired query-image bootstrap replicates conditional on fixed model outputs and gallery, reusing draws. Intervals are pointwise and exploratory. The analysis also computes tie-free MRR bounds by retained-rank band. Repeat the five-band check without changing thresholds in response to observed results.
* Training data overlap with COCO may be unknown. This study concerns the same fitted checkpoints under a change in candidate set. It cannot separate pretraining overlap or establish a causal effect of model age.

## Execution after a separate decision

The following is a runbook only. The fetch command is the only online stage. Plain help and the unit tests do not load checkpoints. Use an isolated environment with compatible Python, NumPy, SciPy, PyArrow, Pillow, huggingface_hub, PyTorch, Transformers and Sentence Transformers (Qwen). Do not modify the existing paper environment. Verify a working combination and lock versions after the smoke tests. The original OpenAI checkpoint uses pytorch_model.bin on the pinned revision, loaded with weights_only=True. Other models use safetensors. Remote model code is disabled. No automatic fallback to a different revision.

Approximate network volume for these models and test files is 9 GB. Allow additional disk space for embeddings and cached files. Check device memory before choosing batch size. Use a fresh root for a changed configuration. Each execution writes under coco_work unless --root is supplied.

```powershell
python -B coco.py --help
python -B coco.py fetch --target text
python -B coco.py fetch --target images
python -B coco.py prepare
# Use one checkpoint per process. Example for clip.
python -B coco.py fetch --target clip
python -B coco.py smoke --target clip --device cuda --batch 2
python -B coco.py encode --target clip --device cuda --batch 2
# Repeat fetch, smoke and encode for openclip, siglip2 and qwen before reporting.
python -B coco.py report
```

Review the smoke output before encoding each model. At this stage interface compatibility and runtime on the laptop are unknown. Check whether Qwen fits, whether its installed backend accepts local PIL inputs, and whether metadata order corresponds to the intended split. No model is silently omitted. Keep image data, captions and checkpoints out of any review bundle.
