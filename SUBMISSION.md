# Submission: multilingual instruction following for Qwen3.5-4B

**Summary.** A LoRA adapter for Qwen3.5-4B that follows checkable instructions ("answer in English", "no commas", "exactly 3 bullet points", "end with this phrase") more reliably in 29 languages. The largest gains are in the lowest-scoring languages: Swahili, Yoruba and Kazakh. It was trained with AutoScientist in two stages, SFT then DPO, on data built with Adaptive Data. Every training answer was verified by the benchmark's rule checker. A second adapter, warm-started from the first, extracts Yoruba, Swahili, Kazakh, Bengali and English messages into JSON for a schema given in the prompt.

**Links**
- Code: https://github.com/dipankarchettri/multilingual-if-qwen3.5-4b
- Adapter: https://huggingface.co/dadodido/Qwen3.5-4B-MIF-LoRA (v7; v6 under tag `v6`)
- Training data: https://huggingface.co/datasets/dadodido/mif-verified-multilingual
- Model answers behind every number: https://huggingface.co/datasets/dadodido/mif-marco-responses
- Intake adapter: https://huggingface.co/dadodido/Qwen3.5-4B-Intake-LoRA, data: https://huggingface.co/datasets/dadodido/structured-intake-multilingual
- Kaggle notebook: https://www.kaggle.com/code/dipankarchettri/multilingual-instruction-following-qwen3-5-4b

## 1. Improvement over the baseline

Marco-Bench-MIF (AIDC-AI; multilingual IFEval, 541 prompts per language), prompt-level strict accuracy: every rule in a prompt must pass. Greedy decoding, identical settings for all models, 95% paired bootstrap intervals over prompts.

| | Base Qwen3.5-4B | Released adapter (v7) | Change |
|---|---|---|---|
| 29 non-English languages | 0.625 | 0.684 | +0.060 (CI +0.053 to +0.067), +9.5% relative |
| 12 trained languages | 0.540 | 0.623 | +0.083, +15% relative |
| 17 languages not in training | 0.684 | 0.727 | +0.043 |
| English | 0.819 | 0.839 | +0.020 |
| Swahili | 0.368 | 0.545 | +0.177, +48% relative |
| Yoruba | 0.266 | 0.433 | +0.167, +63% relative |
| Kazakh | 0.475 | 0.564 | +0.089 |

- All 29 languages improve over the SFT-only v6.
- Regressions:
  - Bengali looping answers rose from 4.8% to 15.9%; Bengali still improves overall (0.519 to 0.584).
  - "First word of paragraph n" rules dropped from 0.706 (v6) to 0.611.
- Each version had a release rule written down before its Marco result. Models were selected on our own dev sets, which no model trained on.

## 2. The training data

- **Stage 1 (SFT): 11,144 rows**, 12 languages plus English.
  - Adaptive Data *Invent* wrote the tasks. Checkable rules from the IFEval families were attached in code.
  - Adaptive Data wrote English answers, and only answers passing every rule were kept.
  - *Localize* and *Translate* carried the tasks into 12 languages, and each row was checked again in its language.
  - Most answers are the model's own samples that passed the checker, stopped cleanly, did not loop and were in the right language.
  - 2,694 answers add rule types the model had not trained on. Each rule was set so that the model's previous answer failed it.
- **Stage 2 (DPO): 19,953 pairs** from 5,914 prompts. Each pairs a passing and a failing answer to the same prompt; the failing answer broke a rule, hit the length limit, looped or was in the wrong language.
- **Decontamination:** no training task shares an 8-word sequence with any Marco prompt.
- **Audit with Visualize:** 7 of the 15 shortest answers met every rule but did not do the task. The released dataset flags all 499 such rows (answers under 200 characters) with `short_answer`, and v7 was required not to increase short answers (16.4% vs 18.0% for v6).

## 3. Real-world usefulness

`CASE_STUDIES.md` relates the results to published Swahili, Yoruba and Kazakh language-model services: maternal-health SMS, farm-advice lines and government services. For each it records what changed and what did not:

- **Swahili:** format rules improved (quotation 0% to 63%, no commas 27% to 61%, letter case 54% to 82%), and runaway answers fell. Word and sentence limits did not change, so SMS length still needs enforcing in code.
- **Yoruba:** answering in the requested language rose from 37% to 74%. Content stays limited by the base model's knowledge of Yoruba.
- **Structured intake:** this follows from the Yoruba finding. The intake adapter turns a message into a JSON record for a person to act on. On 51 Yoruba test messages:
  - field accuracy rose from 0.745 to 0.876;
  - records with every field correct rose from 16 to 43 per 100;
  - records with at most one field wrong rose from 53 to 80 per 100.

  The test messages are machine-translated, so accuracy on real messages is not yet measured. The schema is part of the prompt, and the data generator takes new schemas and languages, so others can extend it.

## 4. Technical implementation and use of Adaption

- **Adaptive Data:**
  - Invent: task prompts.
  - Adapt with blueprints: English answers and intake messages.
  - Localize and Translate: 12 languages.
- **AutoScientist:**
  - SFT runs for v1 to v6.
  - Alignment (DPO) warm-started from v6.
  - SFT warm-started from a Hugging Face adapter for the intake model.
  - Hyperparameter recommendations.
- **Visualize:** dataset charts, and the audit that found and flagged the short-answer problem.
- **Experiments:**
  - **Localize vs Translate** as ways to build multilingual data, compared with matched rows and identical hyperparameters. No significant difference in any version (v1 -0.002, v2 +0.003, v3 +0.001), so the release pools both.
  - **Negative results, kept in the README:**
    - Training on Adaptive Data answers alone made Marco worse (v1 -0.048, looping tripled).
    - Attaching rules to answers that already met them taught the model to ignore rules (v5 -0.054 vs v4).
    - Three SFT versions converged at about 0.646, while the best answer from any of five models passed 0.771 of prompts. That gap motivated the DPO stage.

## 5. Release quality

- **Hugging Face:** both adapters have model cards with results, usage, training details, limitations and versions. The training data is released for both, and the raw model answers for every reported Marco number, so the results can be rescored on CPU.
- **Kaggle:** a notebook rescores the published answers and explores the data, CPU only.
- **GitHub:** the full pipeline (data generation, verification, training launches, evaluation, paired bootstrap), a per-language comparison for every version and an Adaption credits ledger.
- **License:** Apache-2.0 throughout.
- **Limitations:** stated in each card. Rule checks do not measure correctness or fluency, the Bengali looping regression remains, and the intake messages are machine-translated.
