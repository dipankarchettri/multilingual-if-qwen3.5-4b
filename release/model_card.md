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

A LoRA adapter for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). It makes the model follow verifiable instructions more reliably in many languages, such as "answer in 3 paragraphs", "do not use commas", "include the word X at least twice" or "repeat the request first". The adapter was trained with Adaption AutoScientist on data built with Adaption Adaptive Data, and every training answer was checked by the benchmark's rule checker.

Code, pipeline and every evaluation: [{GITHUB}]({GITHUB_URL}). Training data: [{DATASET}](https://huggingface.co/datasets/{DATASET}).

## Results on Marco-Bench-MIF

Prompt-level strict accuracy (all of a prompt's rules must pass) on [Marco-Bench-MIF](https://github.com/AIDC-AI/Marco-Bench-MIF), 541 prompts per language. Greedy decoding, thinking off, max 3,072 new tokens, identical settings for base and adapter. The intervals are 95% paired bootstrap intervals over prompts.

| | Base | This adapter | Change |
|---|---|---|---|
| 29 languages (all non-English files) | {B_ALL} | **{V_ALL}** | {D_ALL} (CI {CI_ALL}) |
| 12 trained languages | {B_TR} | **{V_TR}** | {D_TR} |
| 17 languages never seen in training | {B_HO} | **{V_HO}** | {D_HO} |
| English | {B_EN} | **{V_EN}** | {D_EN} |

The gains are largest where the base model is weakest: Swahili, Yoruba, Greek, Turkish and Korean. It also improves on languages it never saw in training, such as Malay, German, Hungarian and Nepali.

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

- **Data:** 11,144 rows in 12 languages plus English. Every answer passed all of its rules under the Marco/IFEval checker, stopped cleanly, did not loop and was in the right language. See the [dataset card](https://huggingface.co/datasets/{DATASET}).
  1. Adaptive Data invented the tasks and wrote the English answers.
  2. Adaptive Data Localize and Translate carried the tasks into 12 languages.
  3. Most answers are the model's own samples that passed the checker (rejection sampling).
  4. 2,694 answers teach rule types the earlier versions never saw. Each rule was set so that the model's previous answer failed it.
- **Method:** AutoScientist SFT, LoRA r=16, alpha=32, all linear layers of the language model, learning rate 1e-4, batch size 8, 3 epochs, chat format, thinking off.
- **Decontamination:** training tasks share no 8-word sequence with any Marco-Bench-MIF prompt.

## Limitations

- The checks measure whether the rules were followed, not fluency or factual quality.
- The 12 trained languages remain below the 17 unseen ones in absolute terms (0.578 vs 0.695), because the low-resource languages start far lower.
- Marco's `letter_frequency` check replaces non a-z letters with random ASCII letters, so it is noise for non-Latin scripts.
- About 3% of answers still loop until the token limit, the same rate as the base model.
- AutoScientist recorded the base as `togethercomputer/Qwen3.5-4B`, which is not public. This release sets it to `Qwen/Qwen3.5-4B`, and every evaluation above used that model with this adapter.

## License and attribution

- Apache-2.0, same as the base model, Qwen3.5-4B by the Qwen team.
- Benchmark: Marco-Bench-MIF by AIDC-AI (Apache-2.0), derived from google/IFEval.
- Built with Adaption Adaptive Data and AutoScientist for the HackCulture x Adaption Adaptive Intelligence Challenge.
