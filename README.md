# Multilingual instruction following for Qwen3.5-4B

I fine-tuned [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on 12 languages with LoRA, first using supervised fine-tuning (SFT) and then direct preference optimisation (DPO). I evaluated the released adapter on 29 languages with [Marco-Bench-MIF](https://github.com/AIDC-AI/Marco-Bench-MIF). A prompt passes only when the response follows every instruction.

**Cross-lingual transfer.** Across the 17 languages excluded from fine-tuning, the pass rate rose from **68.4% to 72.7%**. This split refers only to fine-tuning. The base model may have encountered these languages during pretraining.

| Evaluation group | Base | Released adapter (dpo-v7) |
| --- | ---: | ---: |
| All 29 languages | 62.5% | 68.4% |
| 12 languages used for fine-tuning | 54.0% | 62.3% |
| 17 languages excluded from fine-tuning | 68.4% | 72.7% |

The overall gain had a 95% paired bootstrap confidence interval of **5.3 to 6.7 percentage points**. Swahili improved from 36.8% to 54.5% and Yoruba from 26.6% to 43.3%. Bengali improved overall, though repeated loops became more common. See [Results](#results) for the full comparison.

[Adapter](https://huggingface.co/dadodido/Qwen3.5-4B-MIF-LoRA) · [Dataset](https://huggingface.co/datasets/dadodido/mif-verified-multilingual) · [Kaggle notebook](https://www.kaggle.com/code/dipankarchettri/multilingual-instruction-following-qwen3-5-4b)

The training data is built with Adaption's Adaptive Data, and every answer is checked by the benchmark's own rule checker before it is kept. Training runs on Adaption's AutoScientist in two stages: supervised fine-tuning on checked answers, then preference optimisation (DPO) on passing vs failing answers. The project also compares **Localize** and **Translate** as ways to build multilingual training data.

Built for the HackCulture x Adaption "Adaptive Intelligence Challenge".

## Motivation

Language-model services in Swahili and Yoruba, such as SMS health and farm-advice services (see [CASE_STUDIES.md](CASE_STUDIES.md)), need output in a specified language, length and format. On Marco-Bench-MIF, base Qwen3.5-4B follows every instruction in a request for 36.8% of Swahili prompts and 26.6% of Yoruba prompts, against 81.9% in English.

| On Marco-Bench-MIF | Qwen3.5-4B | This adapter |
|---|---|---|
| Swahili requests where every instruction is followed | 36.8% | 54.5% |
| Yoruba requests where every instruction is followed | 26.6% | 43.3% |
| Yoruba requests that ask for a specific answer language (mostly "answer in English") and get it | 36.7% | 74.2% |
| Yoruba answers that run on to the length limit | 25.3% | 15.7% |

A Swahili request (Marco-Bench-MIF, key 3617):

> **Prompt:** *Njoo na majina 3 ya kampuni ya programu ya 2B. Hakikisha majina yako yapo kwa Kiingereza na herufi kubwa zote.*
> ("Come up with 3 names for a 2B software company. Make sure your names are in English and all in capital letters.")
>
> **Base Qwen3.5-4B** answers in Swahili, not English, and not in capitals: *"Hapa kuna majina 3 ya kampuni za programu zinazohusiana na namba 2B (kama vile 2B4U, 2B4M, au 2B4X): 1. \*\*2B4U\*\* ..."*
>
> **With this adapter:** *"HERE ARE THREE COMPANY NAMES FOR A 2B PROGRAMMING FIRM: 1. CODE NEXUS 2. DATA VISION 3. SOFTWARE PIONEERS"*

**Deployment context:** [CASE_STUDIES.md](CASE_STUDIES.md) relates the measured changes to published Swahili, Yoruba and Kazakh language-model services, the three training languages with the lowest base scores. It covers what changed, what did not, and which uses the results do and do not support.

**Structured intake:** a second adapter, warm-started from this one, extracts Yoruba, Swahili, Kazakh, Bengali and English messages into JSON for a schema given in the prompt. Yoruba field accuracy rose from 0.745 to 0.876 on machine-translated test messages. See [INTAKE.md](INTAKE.md) ([adapter](https://huggingface.co/dadodido/Qwen3.5-4B-Intake-LoRA), [data](https://huggingface.co/datasets/dadodido/structured-intake-multilingual)).

The method needs no human labels. Any rule a program can check can be added the same way, in any language Adaptive Data can localize or translate into.

## Results

[Marco-Bench-MIF](https://github.com/AIDC-AI/Marco-Bench-MIF), prompt-level strict accuracy (all of a prompt's rules must pass). Greedy decoding, thinking off, identical settings for every model. The intervals are 95% paired bootstrap intervals over prompts.

| Model | 29 languages | 12 trained languages | 17 languages excluded from fine-tuning | English |
|---|---|---|---|---|
| Qwen3.5-4B (base) | 0.625 | 0.540 | 0.684 | 0.819 |
| pooled-v4 | 0.646 | 0.574 | 0.696 | 0.821 |
| pooled-v6 (SFT) | 0.646 | 0.578 | 0.695 | 0.821 |
| **dpo-v7 (released: v6 + DPO)** | **0.684** | **0.623** | **0.727** | **0.839** |

<img src="results/charts/base-vs-v7.png" alt="Marco-Bench-MIF per language, base vs v7" width="640">

- v7 vs base: **+0.060** (CI +0.053 to +0.067) on 29 languages, +0.083 on trained languages, +0.043 on the 17 languages excluded from fine-tuning. English rises from 0.819 to 0.839.
- v7 vs v6: +0.038 (CI +0.032 to +0.044). Every one of the 29 language files improves. The largest gains are in the lowest-scoring languages: Swahili 0.455 to 0.545, Yoruba 0.353 to 0.433, Kazakh 0.506 to 0.564.
- Against base, Swahili goes from 0.368 to 0.545 and Yoruba from 0.266 to 0.433.
- **One regression:** Bengali looping answers rose from 4.8% (base) to 15.9% (v7). Bengali still improves overall (0.519 to 0.584). One rule type fell in v7: "first word of paragraph n" from 0.706 (v6) to 0.611.
- The SFT versions v3, v4 and v6 all reached about 0.646 on Marco, while the best answer of any of five models passes 0.771 of prompts. The model could write passing answers but did not do so reliably, which is what the DPO stage targets.
- **Localize vs Translate:** with identical hyperparameters and matched rows per language, the two arms did not differ significantly in any version (v1 -0.002, v2 +0.003, v3 +0.001; every interval contains 0). The released model pools both.

Full per-language tables are in `results/compare-v7.md` (base, v6, v7), `results/compare-v6.md` and `results/compare-all.md`. Per-rule pass rates are in `results/qwen35-4b-mif-dpo-v7/failures_by_instruction.txt`.

## How the data was made

Training languages: Swahili, Yoruba, Kazakh, Bengali, Urdu, Korean, Japanese, Polish, Turkish, Greek, Ukrainian, Arabic, plus English.

1. **Tasks.** Adaptive Data *Invent* writes plain English tasks. `pipeline/compose.py` attaches 1 to 3 checkable rules from the IFEval families. `pipeline/decontam.py` drops any task sharing an 8-word sequence with a Marco prompt.
2. **English answers.** Adaptive Data writes the answers (`pipeline/adapt_completions.py`). Only answers that pass every rule under the benchmark checker are kept (`pipeline/verify_english.py`).
3. **Localize and Translate arms.** The verified pairs go through Adaptive Data *Localize* (with one country per language) and *Translate* (`pipeline/expand_languages.py`). Each row is checked again in its target language (`pipeline/verify_translated.py`). Both arms are cut to the same rows per language (`pipeline/build_trainsets.py`).
4. **Rejection sampling (v3, v4).** The model writes several answers per prompt, and only answers that pass all rules, stop cleanly, don't loop and are in the right language are kept (`pipeline/distill_generate.py`, `pipeline/distill_select.py`, `pipeline/build_v4.py`). Hard prompts are resampled with the v3 adapter. The Adaptive Data answer is used only when no sample passes.
5. **New rule types (v6).** Rules the model had never trained on (repeat the request, keyword counts, forbidden words, letter counts, first word of paragraph n) are added to training prompts. Each rule is set so that the model's current answer *fails* it. Only new answers that pass are kept, 2,694 of them (`pipeline/build_v6.py`).

6. **Preference pairs (v7).** For every prompt with at least one passing and one failing sample among the base, v3 and v6-stage samples, each distinct failing sample is paired with a passing one (`pipeline/build_v7.py`). That gives 19,953 pairs from 5,914 prompts. Rejected answers broke a rule (13,772), hit the token limit (1,773), were under 80 or over the maximum characters (408), used the wrong language (498) or looped (29); 3,473 v6-stage samples failed the same combined check without a recorded reason. AutoScientist alignment, warm-started from v6, trains on them.

The stage 1 training set, pooled-v6, has 11,144 rows:

| Source | Rows |
|---|---|
| Base-model samples that passed | 5,771 |
| v6 samples (new rule types) | 2,694 |
| v3-model samples | 2,034 |
| Adaptive Data answers | 645 |

Each of the 12 languages has 806 to 970 rows, and English has 528.

### The dataset in Adaption Visualize

Adaption Visualize drew these charts from a 5,000-row sample of the 11,144 rows. The proportions match the full set; the exact counts are in the table above. The upload is `pipeline/visualize_export.py`.

<table>
<tr><td width="50%" valign="top"><img src="results/visualize/rows-by-language-arm.png" alt="Rows by language and arm" width="100%"><br>Localize and Translate are balanced in every language.</td><td width="50%" valign="top"><img src="results/visualize/rule-families.png" alt="Rule families" width="100%"><br>Every rule family is covered.</td></tr>
<tr><td width="50%" valign="top"><img src="results/visualize/completion-length.png" alt="Completion length by language" width="100%"><br>No language has stub answers; Japanese and Korean are shorter in characters, as expected for their scripts.</td><td width="50%" valign="top"><img src="results/visualize/v6-passed-by-rule.png" alt="v6 answers by rule type" width="100%"><br>v6 answers kept by rejection sampling, by new rule type.</td></tr>
<tr><td width="50%" valign="top"><img src="results/visualize/rows-by-source.png" alt="Rows by source" width="100%"><br>Most answers are the model's own samples that passed the checker.</td><td width="50%"></td></tr>
</table>

### What the Visualize audit found: answers that satisfy the rules but skip the task

We asked Visualize to compare answer length by source and to judge the 15 shortest answers. **7 of the 15 meet every formatting rule but don't do what the prompt asks.** For example, a Swahili request for a wedding speech in English capitals with a P.S. was answered with *"P.S. THIS IS A TEST MESSAGE TO VERIFY THE SYSTEM CAPABILITIES AND RESPONSE FORMAT."* That passes every check.

The cause is the method. Rejection sampling keeps whatever passes the checker, and short answers pass more easily: fewer commas to avoid, fewer letters to count, fewer words to capitalize. The harder the rules, the stronger the pull. We confirmed it on the full 11,144 rows:

| Answer source | Under 200 characters |
|---|---|
| Adaptive Data answers | 2.6% |
| Base-model samples | 3.3% |
| v3-model samples (hard prompts) | 6.1% |
| v6 samples (new rule types) | 6.3% |

What we did:
1. The released dataset flags all 499 such rows (4.5%) with `short_answer`, so users can drop them.
2. The dataset card documents the issue.
3. The fix for the next version is a helpfulness check next to the rule checker before an answer is kept.

This is a limit of every rule-only verifier, Marco-Bench-MIF included: the benchmark would score that "TEST MESSAGE" answer as correct.

Training: stage 1 AutoScientist SFT, LoRA r16 / alpha 32 on all linear layers, lr 1e-4, batch 8, 3 epochs, chat format. Stage 2 AutoScientist alignment (DPO) warm-started from the stage 1 adapter, lr 1e-5, 1 epoch.

## Decisions and negative results

Each version's ship rule was written down before its result was seen. Models were chosen on our own dev sets (`data/dev/`, `data/dev5/`, never trained on), and Marco was used only for the final check.

- **v1/v2:** training on Adaptive Data answers alone made Marco **worse** (v1 -0.048). Looping answers roughly tripled (3.0% of answers at base, 9.1% after v1).
- **v3:** rejection sampling the model's own passing answers fixed this (+0.020).
- **v5 (negative):** attaching rules to answers that already satisfied them taught the model to *ignore* rules. Marco fell by 0.054 vs v4, and keyword, forbidden-word and length rules dropped sharply. The lesson: a rule only teaches when the answer had to change to meet it. v6 is built on that.
- **v6:** tied v4 on Marco (+0.0006), but beat it by +0.025 on dev5, whose rule wording no model was trained on.
- **DPO:** the first attempt was not possible: AutoScientist alignment needs at least 12,000 preference pairs, and one pair per prompt gave 4,203. Pairing every failing sample gave 19,953 (v7). v7 passed the dev5 gate (+0.068 vs v6) and every Marco condition: all-29 gain, no held-out loss, English and loop rate not worse, and no rise in very short answers (16.4% under 200 characters vs 18.0% for v6).

Checker caveats worth knowing:
- Marco's `letter_frequency` check replaces any non a-z letter with a random ASCII letter, so for non-Latin scripts it scores noise. We seed it per prompt to make scores reproducible.
- `forbidden_words` uses `\b` word boundaries, which rarely match in Japanese or Chinese.

## Repository layout

```
pipeline/     data building, Adaptive Data calls, AutoScientist launches
eval/         vLLM generation (generate.py), scoring (score.py), paired bootstrap (compare.py)
data/marco/   Marco-Bench-MIF benchmark files (never used for training)
data/dev*/    our dev sets (Adaptive Data invented + translated; never used for training)
results/      summaries and comparisons for every run (raw responses are not committed)
third_party/  IFEval / Marco multilingual checker (Apache-2.0, unmodified)
```

## Reproduce the evaluation

```bash
# scorer + Adaption SDK
uv venv .venv-tools && uv pip install -p .venv-tools adaption langdetect nltk absl-py immutabledict regex
# vLLM 0.19.1 (Qwen3.5 support)
uv venv .venv-vllm && uv pip install -p .venv-vllm vllm==0.19.1

eval/run_eval.sh Qwen/Qwen3.5-4B results/base --no-thinking --max-tokens 3072
eval/run_eval.sh Qwen/Qwen3.5-4B results/v7 --lora <adapter dir> --lora-rank 16 --no-thinking --max-tokens 3072
.venv-tools/bin/python eval/compare.py results/base results/v7
```

vLLM outputs at temperature 0 depend on the GPU memory share (batch mix), so compare models only at the same `--gpu-mem`; we used 0.35.

## License and attribution

- Code: Apache-2.0 (`LICENSE`).
- Base model: Qwen3.5-4B, Apache-2.0.
- Benchmark: Marco-Bench-MIF by AIDC-AI, Apache-2.0 (`third_party/NOTICE-Marco-LLM`), based on google/IFEval.
- Checker code: Google Research IFEval, Apache-2.0.
- Data generation: Adaption Adaptive Data. Training: Adaption AutoScientist.
