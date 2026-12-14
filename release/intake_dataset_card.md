---
license: apache-2.0
pretty_name: Structured intake (Yoruba, Swahili, Kazakh, Bengali, English)
language: [yo, sw, kk, bn, en]
tags: [information-extraction, structured-output, json, yoruba, synthetic, adaption]
configs:
  - config_name: default
    data_files: [{split: train, path: data/train.jsonl}, {split: test, path: data/test.jsonl}]
---

# Structured intake: message to JSON

Free-text messages with a JSON schema and the correct record. The messages are a farmer reporting a crop problem, a patient describing symptoms, a resident reporting a civic issue, a trader buying or selling, or (test only) a transport request. Used to train [{MODEL}](https://huggingface.co/{MODEL}). Code: [{GITHUB}]({GITHUB_URL}) (`INTAKE.md`).

| Split | Rows | Notes |
|---|---|---|
| train | {N_TRAIN} | Four schemas: farm_report, clinic_intake, civic_report, market_message |
| test | {N_TEST} | The same four schemas plus held-out `transport_request` (`held_out_schema: true`) |

Fields: `lang`, `schema`, `message` (the text in `lang`), `message_en` (the English source it was translated from), `prompt` (instruction + schema + message), and `completion` (train) or `label` (test, a JSON string).

## How it was made

1. **Sample a record** with region-plausible values (Nigerian, Kenyan/Tanzanian, Kazakh or Bangladeshi towns, crops and prices). Zero to two optional fields are left unstated; their label is `null`.
2. **Write the English message.** Adaption Adaptive Data writes it in the sender's voice, stating exactly those facts.
3. **Check the English message:** numbers as digits, the town and crop present, and no town when the label is `null`.
4. **Translate.** Adaption Adaptive Data Translate puts it into Yoruba, Swahili, Kazakh or Bengali.
5. **Check the translation:** every number survives as digits, and for Yoruba and Swahili the town name survives.

The labels are therefore correct by construction for the English message. Errors can enter in translation: a symptom or commodity word that was translated imprecisely, or a translation that implies more or less than the English. The checks catch only numbers and place names. Translate returned no translation for part of the rows (for Yoruba, 914 of 1,820 after three passes), and those rows are absent.

## Limitations

- The messages are machine-written and machine-translated, not real user messages.
- Field names, field order and instruction wording vary between rows, so the prompt format is not fixed.
