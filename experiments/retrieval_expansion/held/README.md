# The four systems held by the gate: causes, new runs and the rule for clearing them

Written on 2026-12-22, before any of the runs below. The locked design (Section 3) stops a system when nDCG@10 on one of the four
gate sets is more than one point from the published value, until the difference is explained. The first gate cleared 11 of the
15 dense systems and held four. The others went on.

| System | SciFact | NFCorpus | ArguAna | FiQA |
| --- | --- | --- | --- | --- |
| nomic | 70.32 / 70.28 | 34.60 / 34.67 | **48.21 / 52.02** | 37.45 / 37.46 |
| qwen3-0.6b | 70.01 / 69.72 | 36.16 / 36.71 | **69.19 / 70.97** | 47.03 / 46.61 |
| qwen3-4b | 78.24 / 78.33 | 41.00 / 41.10 | 74.77 / 75.64 | **61.61 / 62.65** |
| e5-mistral | **29.90 / 76.42** | **16.01 / 38.58** | **24.94 / 61.65** | **11.81 / 56.81** |

Ours / published, 100 x nDCG@10. Bold: more than one point apart.

## Causes, from reading the code of the libraries and of the published runs

- **e5-mistral: a loading fault on our side.** Its `tokenizer_config.json` asks for `</s>` after every text (`add_eos_token`), and the
  model takes its vector from the last token. Transformers 5.27 drops this key when the repository has a `tokenizer.json`
  (`tokenization_utils_base.py`, `_from_pretrained`), and the template in that file adds only `<s>`. Every text therefore ended
  without `</s>`, and the vector came from the last word. A miniature of the tokenizer files shows the same with the same
  library version. Setting the key after loading brings `</s>` back, also when a text is cut at the limit.
- **nomic: another prefix in the published run.** The published ArguAna value comes from MTEB 1.18.0. Its wrapper for this model puts
  the name of the prompt before each text, not the prompt itself: `query: ` and `passage: ` instead of `search_query: ` and
  `search_document: ` (`mteb/models/nomic_models.py`, `get_prompt_name`). The other three published values come from the model card.
  The card's own ArguAna value is 48.01, and ours is 48.21.
- **qwen3-0.6b and qwen3-4b: two settings of the published runs.** The authors' evaluation (`QwenLM/Qwen3-Embedding`,
  `evaluation/run_mteb.sh` and `task_prompts.json`) reads up to 8,192 tokens, and we read 512. On ArguAna it also puts the task
  instruction before the documents.

## New runs

1. `tokens.py`, no GPU. For all 15 dense systems, the token ids as loaded are compared with those that the system's own files ask
   for. The gate allows one point, so it cannot rule out a small loading fault in the 11 systems it cleared.
2. `explain.py`: the gate again for the four systems.

| Setting | System | What differs from the study's settings |
| --- | --- | --- |
| study | e5-mistral | nothing; `</s>` is restored |
| published | e5-mistral | up to 4,096 tokens; `</s>` is restored |
| published | qwen3-0.6b, qwen3-4b | up to 8,192 tokens; on ArguAna the task instruction also before the documents |
| published_fp16 | qwen3-0.6b, qwen3-4b | the same in fp16, the precision of the authors' script |
| published | nomic, ArguAna only | the prefixes of the MTEB wrapper, its centring of the vectors, up to 8,192 tokens |

## Rule

A system is cleared when all four published values are within one point under one of these settings. For nomic, the three values
from the model card are compared with the first gate, which used the card's prefixes. A system that is not cleared is not run.

## What changes in the study

Every cleared system runs with the study's settings, as locked: at most 512 tokens and the default query prefix of its card. Nothing
changes for nomic and the two Qwen3 models. For e5-mistral the only change is the restored `</s>` (`repair.py`, which wraps the locked
programs). Its scores on NanoBEIR as released were computed without `</s>`; they are set aside and computed again.
