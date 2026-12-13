---
license: apache-2.0
language: [sw, yo, kk, bn, ur, ko, ja, pl, tr, el, uk, ar, en]
task_categories: [text-generation]
tags: [instruction-following, multilingual, ifeval, localization, translation, rejection-sampling, adaption]
pretty_name: Verified multilingual instruction following
size_categories: [10K<n<100K]
configs:
  - config_name: default
    data_files: [{split: train, path: data/train.jsonl}]
  - config_name: localize
    data_files: [{split: train, path: data/localize.jsonl}]
  - config_name: translate
    data_files: [{split: train, path: data/translate.jsonl}]
  - config_name: dpo
    data_files: [{split: train, path: data/dpo.jsonl}]
---

# Verified multilingual instruction following

These are prompts with checkable rules, such as "answer in 3 paragraphs", "no commas", "use the word X at least twice" or "repeat the request first". They come with answers in 12 languages plus English, and **every answer passes all of its rules** under the Marco-Bench-MIF / IFEval checker. The data was built with Adaption Adaptive Data and used to train [{MODEL}](https://huggingface.co/{MODEL}). Code: [{GITHUB}]({GITHUB_URL}).

Languages: Swahili, Yoruba, Kazakh, Bengali, Urdu, Korean, Japanese, Polish, Turkish, Greek, Ukrainian, Arabic, English.

## Configs

| Config | Rows | What it is |
|---|---|---|
| `default` | {N_TRAIN} | Stage 1 (supervised) training set of the released adapter: the model's own checked answers, new-rule-type answers and Adaptive Data answers |
| `dpo` | {N_DPO} | Stage 2 (preference) pairs: for one prompt, a passing answer (`chosen`) and a failing one (`rejected`, with `rejected_reason`) |
| `localize` | {N_LOC} | Localize arm: verified English pairs carried into each language with Adaptive Data **Localize** (adapted to one country per language), then re-checked |
| `translate` | {N_TRA} | Translate arm: the same English pairs through Adaptive Data **Translate**, then re-checked |

`localize` and `translate` are paired: the same source tasks (`row_id`) and the same row counts per language. That makes them a controlled comparison of the two ways of building multilingual data. Trained under identical settings, they gave no significant difference on Marco-Bench-MIF (v1 -0.002, v2 +0.003, v3 +0.001; every 95% interval contains 0).

## Fields

| Field | Meaning |
|---|---|
| `row_id` | Source task id (shared across languages and arms) |
| `lang` | Language code |
| `arm` | `localize`, `translate`, or `both` (English rows) |
| `kind` | `native` (the answer is in `lang`) or `cross` (a prompt in `lang` asking for an English answer) |
| `prompt`, `completion` | The prompt with its rules, and the verified answer |
| `instruction_id_list` | IFEval rule ids, for example `punctuation:no_comma` |
| `kwargs` | JSON string: one parameter dict per rule, in the same order, as the IFEval checker expects |
| `source` | Where the answer came from (`default` config only), see below |
| `v6_type` | For v6 rows, the new rule type the row teaches |
| `short_answer` | `true` if the answer is under 200 characters. Some of these satisfy the rules but skip the task (see Known limits); filter them out if that matters for your use |

`source` in the `default` config:

| Source | Rows | What it is |
|---|---|---|
| `base` | {S_BASE} | Qwen3.5-4B's own sampled answer that passed every check |
| `v6_v4_sample` | {S_V6} | Answer to a rule type the model had never trained on. The rule was set so that the previous model's answer failed it, and only new answers that pass are kept |
| `v3` | {S_V3} | Answer from the v3 adapter for prompts where no base sample passed |
| `adaptive_data` | {S_AD} | Adaptive Data's localized or translated answer, used when no model sample passed |

## How it was built

1. **Tasks:** Adaptive Data *Invent* wrote plain English tasks. Each task got 1 to 3 rules from the IFEval families. Tasks sharing any 8-word sequence with a Marco-Bench-MIF prompt were dropped.
2. **English answers:** Adaptive Data wrote the answers, and only answers passing every rule were kept.
3. **Twelve languages:** Adaptive Data *Localize* and *Translate* carried the pairs into the 12 languages. Each row was re-checked in its target language, including numbers, script and language. The `localize` and `translate` configs are these rows.
4. **Rejection sampling:** for each prompt the model wrote several answers. An answer was kept only if it passed all rules, stopped cleanly, did not loop and was in the right language.
5. **New rule types (v6):** rules the model kept failing were added (repeat the request, keyword counts, forbidden words, letter counts, first word of paragraph n). Each was set so that the previous answer failed it. Attaching rules that an answer already satisfied made the model worse (-0.054 on Marco), so only answers that had to change were kept.

## Known limits

- **Some answers satisfy the rules but skip the task.** An audit with Adaption Visualize found this. Of the 15 shortest answers, 7 meet every formatting rule but don't do what the prompt asks. For example, a Swahili request for a wedding speech in English capitals with a P.S. got *"P.S. THIS IS A TEST MESSAGE TO VERIFY THE SYSTEM CAPABILITIES AND RESPONSE FORMAT."* Short answers make rules easier to meet (fewer commas, fewer letters to count, fewer words to capitalize). So rejection sampling favours them, and more so under harder rules: 6.1 to 6.3% of model-sampled v3 and v6 answers are under 200 characters, against 3.3% of base samples and 2.6% of Adaptive Data answers. Across all 11,144 rows, 499 (4.5%) are under 200 characters and are flagged `short_answer`; not all of them skip the task. The rule checker measures compliance, not helpfulness.
- Rules are checked mechanically; fluency and factual quality are not verified.
- Japanese has the fewest rows (lowest re-check yield after translation).
- `letter_frequency` rules exist only for Latin-script answers, since the checker's letter count is unreliable for other scripts.

## License and attribution

Apache-2.0. Created with Adaption Adaptive Data (Invent, Localize, Translate) and Qwen3.5-4B (Apache-2.0). The rule ids and checker come from google/IFEval and Marco-Bench-MIF (Apache-2.0). No Marco-Bench-MIF prompts are included.
