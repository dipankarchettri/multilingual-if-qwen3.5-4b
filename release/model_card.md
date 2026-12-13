---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language: [sw, yo, kk, bn, ur, ko, ja, pl, tr, el, uk, ar, en]
tags: [lora, instruction-following, multilingual, ifeval, marco-bench-mif, adaption, autoscientist]
datasets: [{DATASET}]
---

# Qwen3.5-4B-MIF-LoRA

A LoRA adapter for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). It makes the model follow verifiable instructions more reliably in many languages, such as "answer in 3 paragraphs", "do not use commas", "include the word X at least twice" or "repeat the request first". It was trained with Adaption AutoScientist in two stages, supervised fine-tuning and then preference optimisation (DPO), on data built with Adaption Adaptive Data. Every training answer was checked by the benchmark's rule checker.

Code, pipeline and every evaluation: [{GITHUB}]({GITHUB_URL}). Training data: [{DATASET}](https://huggingface.co/datasets/{DATASET}).

## Results on Marco-Bench-MIF

Prompt-level strict accuracy (all of a prompt's rules must pass) on [Marco-Bench-MIF](https://github.com/AIDC-AI/Marco-Bench-MIF), 541 prompts per language. Greedy decoding, thinking off, max 3,072 new tokens, identical settings for base and adapter. The intervals are 95% paired bootstrap intervals over prompts.

| | Base | This adapter | Change |
|---|---|---|---|
| 29 languages (all non-English files) | {B_ALL} | **{V_ALL}** | {D_ALL} (CI {CI_ALL}) |
| 12 trained languages | {B_TR} | **{V_TR}** | {D_TR} |
| 17 languages never seen in training | {B_HO} | **{V_HO}** | {D_HO} |
| English | {B_EN} | **{V_EN}** | {D_EN} |

The largest changes are in the languages where the base model scores lowest: Swahili, Yoruba and Kazakh. Languages not seen in training also improve.

<details><summary>Per language</summary>

{PER_LANG}

</details>

## Usage

This is the tested path, as used for every number above (vLLM 0.19.1):

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from huggingface_hub import snapshot_download

adapter = snapshot_download("{MODEL}")
llm = LLM(model="Qwen/Qwen3.5-4B", enable_lora=True, max_lora_rank=16,
          language_model_only=True, max_model_len=8192)
messages = [[{"role": "user", "content": "Andika shairi fupi kuhusu bahari. Usitumie koma yoyote."}]]
out = llm.chat(messages, SamplingParams(temperature=0.0, max_tokens=3072),
               lora_request=LoRARequest("mif", 1, adapter),
               chat_template_kwargs={"enable_thinking": False})
print(out[0].outputs[0].text)
```

## Training

Two stages, both on AutoScientist, with LoRA r=16, alpha=32, on all linear layers of the language model, chat format and thinking off:

1. **Supervised fine-tuning (v6)** on 11,144 rows in 12 languages plus English: learning rate 1e-4, batch size 8, 3 epochs. Every answer passed all of its rules under the Marco/IFEval checker, stopped cleanly, did not loop and was in the right language.
   - Adaptive Data invented the tasks and wrote the English answers.
   - Adaptive Data Localize and Translate carried them into 12 languages.
   - Most answers are the model's own samples that passed the checker (rejection sampling).
   - 2,694 answers cover rule types that earlier versions had not seen.
2. **Preference optimisation (v7)**, warm-started from the v6 adapter, on 19,953 pairs from 5,914 prompts. Each pair is a passing and a failing answer to the same prompt; the failing answer broke a rule, ran too long, looped or used the wrong language. Platform-derived settings: learning rate 1e-5, 1 epoch.

Both datasets are in [{DATASET}](https://huggingface.co/datasets/{DATASET}) (`default` and `dpo` configs). Training tasks share no 8-word sequence with any Marco-Bench-MIF prompt. Versions were selected on separate dev sets. Each version's release rule was fixed before its Marco result; see the GitHub repository.

## Limitations

- The checks measure whether the rules were followed, not fluency or factual quality.
- The 12 trained languages remain below the 17 unseen ones in absolute terms ({V_TR} vs {V_HO}), because several of them start far lower.
- Marco's `letter_frequency` check replaces non a-z letters with random ASCII letters, so it is noise for non-Latin scripts.
- 2.8% of answers loop until the token limit (base: 3.0%). Bengali is an exception at 15.9% (base: 4.8%).
- "First word of paragraph n" rules dropped from 0.706 (v6) to 0.611 in v7.
- AutoScientist recorded the base as `togethercomputer/Qwen3.5-4B`, which is not public. This release sets it to `Qwen/Qwen3.5-4B`, and every evaluation above used that model with this adapter.

## Versions

| Version | Marco-Bench-MIF, 29 languages | Notes |
|---|---|---|
| v6 (Hub tag `v6`) | 0.646 | SFT only |
| v7 (current `main`) | {V_ALL} | SFT + DPO |

## License and attribution

- Apache-2.0, same as the base model, Qwen3.5-4B by the Qwen team.
- Benchmark: Marco-Bench-MIF by AIDC-AI (Apache-2.0), derived from google/IFEval.
- Built with Adaption Adaptive Data and AutoScientist for the HackCulture x Adaption Adaptive Intelligence Challenge.
