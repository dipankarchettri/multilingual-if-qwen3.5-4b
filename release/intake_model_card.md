---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language: [yo, sw, kk, bn, en]
tags: [lora, information-extraction, structured-output, json, yoruba, multilingual, adaption, autoscientist]
datasets: [{DATASET}]
---

# Qwen3.5-4B-Intake-LoRA

A LoRA adapter for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Given a JSON schema and a free-text message in Yoruba, Swahili, Kazakh, Bengali or English, it outputs the record as JSON. The schema is part of the prompt, so other field sets can be used without retraining.

The adapter continues training from the instruction-following adapter [{MIF_MODEL}]({MIF_MODEL_URL}) (v7). Training data was built with Adaption Adaptive Data, and training ran on Adaption AutoScientist. Code: [{GITHUB}]({GITHUB_URL}), see `INTAKE.md`.

## Results

The test set has 208 messages. 8 of them (6 Yoruba, all `market_message`) match a training message exactly. Without them the Yoruba gain is +0.126 vs base (CI +0.080 to +0.171) and +0.115 vs v7, so the comparison below is not driven by them. Four schemas were used in training; `transport_request` was held out. Greedy decoding, thinking off.

- **Field accuracy:** share of schema fields exactly equal to the label (type-strict; lists compared as sets).
- **Exact record:** every field correct.

{TABLE}

Paired bootstrap on Yoruba seen-schema field accuracy (pre-registered comparison):

{STATS}

- **Generalisation:** on the held-out schema, non-English messages pooled (n=32), field accuracy is 0.844 vs 0.826 for base (+0.018, CI -0.009 to +0.045). This is not a clear change: the adapter's gain is on the schemas it was trained with.
- **Instruction following:** the adapter is worse at general instruction following than the adapter it started from. On our dev set (dev5) it scores below v7:

{DEV5}

  Use [{MIF_MODEL}]({MIF_MODEL_URL}) for general instruction following and this adapter for extraction.

## Prompt format

```
You are an intake assistant. Turn the message into JSON matching the schema. Allowed values only; null if not stated. No other text.

Schema:
{
  "age_years": integer,
  "sex": one of ["female", "male"],
  "symptoms": list of zero or more of ["fever", "cough", "headache", "diarrhea", "vomiting", "rash", "chest_pain", "difficulty_breathing", "body_pain"],
  "village_or_town": one of ["Ibadan", "Ogbomoso", "Abeokuta", ...] or null,
  "danger_sign": true or false (true if symptoms include chest_pain or difficulty_breathing, otherwise false)
}

Message:
<message>
```

Training varied the instruction wording, field names, field order and schema layout (JSON-like or a field list). Fields are of four kinds: one value from a list, a list of values, an integer, or true/false.

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from huggingface_hub import snapshot_download

adapter = snapshot_download("{MODEL}")
llm = LLM(model="Qwen/Qwen3.5-4B", enable_lora=True, max_lora_rank=16, language_model_only=True, max_model_len=8192)
out = llm.chat([[{"role": "user", "content": prompt}]], SamplingParams(temperature=0.0, max_tokens=1024),
               lora_request=LoRARequest("intake", 1, adapter), chat_template_kwargs={"enable_thinking": False})
```

Validate the output against the schema in code before using it.

## Training

- **Data:** {N_TRAIN} extraction examples (Yoruba 526, English 480, Swahili 338, Kazakh 213, Bengali 122), plus 2,500 rows of the instruction-following training set as replay. See [{DATASET}](https://huggingface.co/datasets/{DATASET}).
- **Labels:** labels are not annotated. A record is sampled first, Adaptive Data writes an English message stating exactly its facts, and Adaptive Data Translate translates it. Messages whose numbers or place names did not survive are dropped.
- **Method:** AutoScientist SFT, warm-started from {MIF_MODEL} v7 (Hub commit `9dc5de3b`, LoRA r=16, alpha=32), learning rate 1e-4, batch size 8, 2 epochs.

## Continue training

- **On AutoScientist:** pass `warm_start={"hf_repo": "{MODEL}", "revision": "<commit>"}`. A warm start keeps this adapter's LoRA shape, so leave `lora_*` out of the hyperparameters.
- **With open-source tools:** load the adapter with PEFT and keep training. The data generator (`pipeline/intake_schemas.py`, `pipeline/build_intake.py`) takes new schemas and regions; see `INTAKE.md` in the GitHub repository.

## Limitations

- **The messages are machine-written.** They were generated in English and machine-translated, not written by real senders. Real messages are longer, use dialect and spelling variation, and mix languages. Accuracy on them is not measured here.
- **The model learned the translator's vocabulary.** Symptom, commodity and unit terms account for most of the remaining Yoruba errors. The checks cover numbers and place names only, so where the translator's word choice was imprecise, the model may have learned that choice.
- **Small test groups.** Some groups have fewer than 10 messages (Bengali, held-out Yoruba), so their numbers are rough.
- **Extraction is not triage.** The `danger_sign` field follows the rule stated in the schema, not a clinical assessment. A person should act on the record.

## License

Apache-2.0. Base model Qwen3.5-4B (Apache-2.0). Built with Adaption Adaptive Data and AutoScientist for the HackCulture x Adaption Adaptive Intelligence Challenge.
