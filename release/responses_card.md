---
license: apache-2.0
pretty_name: Marco-Bench-MIF responses (Qwen3.5-4B base vs MIF LoRA)
tags: [evaluation, marco-bench-mif, ifeval, multilingual]
---

# Marco-Bench-MIF responses: Qwen3.5-4B base vs MIF LoRA versions

These are the raw model answers behind every Marco-Bench-MIF number reported for [{MODEL}](https://huggingface.co/{MODEL}). Rescoring them reproduces the results without a GPU. The code is at [{GITHUB}]({GITHUB_URL}): `eval/score.py` scores and `eval/compare.py` runs the paired bootstrap.

| Folder | Model |
|---|---|
| `base/` | Qwen/Qwen3.5-4B |
| `pooled-v4/` | Qwen3.5-4B + v4 adapter (previous version) |
| `pooled-v6/` | Qwen3.5-4B + v6 adapter (SFT; Hub tag `v6` of [{MODEL}](https://huggingface.co/{MODEL})) |
| `dpo-v7/` | Qwen3.5-4B + [{MODEL}](https://huggingface.co/{MODEL}) v7 (SFT + DPO, released) |

There is one `<file>.jsonl` per Marco-Bench-MIF file (35 files, 541 prompts each). Each row has `key`, `prompt`, `response`, `finish_reason` and `num_tokens`. `meta.json` records the exact generation settings, and `summary.json` holds the scores.

All models were run with the same settings: vLLM 0.19.1, greedy decoding, thinking off, max 3,072 new tokens, max_model_len 8,192, bf16, GPU memory share 0.35. vLLM outputs at temperature 0 depend on batch composition, so regenerating them may differ slightly from these files; scoring these files gives the reported numbers exactly.

Prompts are from [Marco-Bench-MIF](https://github.com/AIDC-AI/Marco-Bench-MIF) (AIDC-AI, Apache-2.0, derived from google/IFEval).
