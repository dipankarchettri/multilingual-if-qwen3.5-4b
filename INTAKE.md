# Structured intake adapter

A second LoRA adapter for Qwen3.5-4B ([adapter](https://huggingface.co/dadodido/Qwen3.5-4B-Intake-LoRA), [data](https://huggingface.co/datasets/dadodido/structured-intake-multilingual)). It turns a free-text message (Yoruba first, also Swahili, Kazakh, Bengali and English) into a JSON record for a schema given in the prompt. It was built because the Yoruba results of the instruction-following adapter showed good format compliance but thin content ([CASE_STUDIES.md](CASE_STUDIES.md)). In extraction, the needed information is in the message itself, so the model's limited knowledge of Yoruba matters less.

## Task

The schema is part of the prompt, so the same adapter can be used with other fields:

```
Extract the information in the message below into JSON that follows this schema. Use only the allowed values.
Use null for anything the message does not say. Output only the JSON.

Schema:
{
  "crop": one of ["cassava", "maize", "yam", "cowpea", "tomato", "cocoa", "rice", "pepper"],
  "problem": one of ["pest", "disease", "drought", "flooding", "poor_soil", "storage_loss"],
  "days_since_start": integer or null,
  "spreading": true or false or null,
  "location": one of ["Ibadan", "Ogbomoso", ...] or null,
  ...
}

Message:
<a message in Yoruba>
```

Output: `{"crop": "pepper", "problem": "storage_loss", "days_since_start": 12, "spreading": true, "location": "Osogbo", ...}`

Every field is a value from a fixed list, a list of such values, an integer or true/false, so every answer can be scored exactly. Field names, field order, schema layout and instruction wording vary between examples. That trains the model to follow whatever schema it is given.

| Schema | Fields | Use |
|---|---|---|
| `farm_report` | crop, problem, symptoms, days since start, spreading, farm size, location, urgency | Farm-advice line |
| `clinic_intake` | age, sex, symptoms, days sick, pregnant, location, danger sign (derived by a rule stated in the schema) | Community health line |
| `civic_report` | issue, location, duration, households affected, requested action, urgency | Council complaints line |
| `market_message` | intent, commodity, quantity, unit, price per unit, market | Market information service |
| `transport_request` (**held out**) | origin, destination, passengers, day, time of day, luggage, vehicle | Test only: checks that the model follows a schema it never saw |

## Data: record first, then text

Labels are correct by construction rather than annotated:

1. **Sample a record** for a schema, with values plausible for the region: Nigerian, Kenyan/Tanzanian, Kazakh or Bangladeshi towns and crops. Zero to two optional fields are left out of the message; their label is `null`.
2. **Adaptive Data writes an English message** stating exactly those facts, in the sender's voice (`datasets.adapt` with a blueprint: include every listed fact and no others).
3. **Check the English message:** every number appears as digits, the named town and crop appear, and no town appears when the label says `null`.
4. **Adaptive Data Translate** puts the message into Yoruba, Swahili, Kazakh or Bengali.
5. **Check the translation:** every number still appears as digits (Latin or Bengali numerals), and for Yoruba and Swahili the town name survives.

Code: `pipeline/intake_schemas.py` (schemas, regions, prompt rendering) and `pipeline/build_intake.py` (records, Adaptive Data calls, checks, training rows, test set, scoring).

## Losses in the data

- **English messages:** 3,638 of 3,640 passed the checks.
- **Translations:** Translate returned no translation for a large share of rows, even after re-sending the missing rows twice. For Yoruba, 914 of 1,820 messages came back.
- **Final counts:** after the number and town checks, 1,679 training rows remain (Yoruba 526, English 480, Swahili 338, Kazakh 213, Bengali 122) and 208 test rows (Yoruba 55).
- **Bias:** the Yoruba messages kept are somewhat shorter than those dropped (median 85 vs 98 English characters; 1.35 vs 1.59 numbers per message), so the data leans towards simpler messages.

## Training

AutoScientist SFT, warm-started from the released instruction-following adapter (v7, Hub commit `9dc5de3b`), using the adapter's own LoRA shape (r16/a32). Learning rate 1e-4, batch size 8, 2 epochs. The 1,679 intake rows were mixed with 2,500 rows of the instruction-following training set (answers of 200 characters or more) as replay. Launch: `pipeline/launch_intake.py`; evaluation chain: `pipeline/run_intake_gpu.sh`.

## Results

Pre-registered before training: release the adapter if its Yoruba seen-schema field accuracy beats both base and the released instruction-following adapter, with the bootstrap interval above 0. Its instruction following (dev5) is reported but was not part of the rule.

| Group (n) | Base | v7 (instruction following) | Intake adapter |
|---|---|---|---|
| Yoruba, seen schemas (51) | 0.745 | 0.758 | **0.876** |
| Swahili, seen schemas (29) | 0.783 | 0.778 | **0.891** |
| Kazakh, seen schemas (33) | 0.890 | 0.890 | **0.979** |
| Bengali, seen schemas (9) | 0.944 | 0.944 | 0.968 |
| English, seen schemas (39) | 0.956 | 0.956 | **0.996** |
| Held-out schema, non-English pooled (32) | 0.826 | | 0.844 |

Field accuracy: the share of fields exactly equal to the label. Every model produced valid JSON for every message.

- **Yoruba:** +0.131 vs base (95% CI +0.089 to +0.176) and +0.118 vs v7 (CI +0.079 to +0.155). The rule is met. Records with every field correct rose from 16% (base) to 43%.
- **Held-out schema:** +0.018 (CI -0.009 to +0.045), not a clear change. The gain comes from the trained schemas. A new schema would need its own training data, which the generator produces.
- **Remaining Yoruba errors** are mostly vocabulary: market units (9 of 22 wrong), commodities (8 of 16) and symptom lists. Missing values set to `null` fell from 35 to 7, and invented values from 10 to 5.
- **Instruction following drops:** on dev5, the intake adapter scores 0.358 against 0.427 for v7 (-0.068, CI -0.102 to -0.036), about the level of v6. The 2,500 replay rows did not prevent this. Use the two adapters for their own tasks.

- **Test overlap:** 8 test messages (6 Yoruba, all `market_message`) have an identical message or English source in the training set; short template-like market messages repeat. Without them, Yoruba field accuracy is 0.744 (base), 0.756 (v7) and 0.870 (intake). The gain is +0.126 vs base (CI +0.080 to +0.171) and +0.115 vs v7 (CI +0.077 to +0.154), so the conclusion holds.

Full table: `results/compare-intake.md`.

## Limitations

- **The messages are machine-written.** They were generated in English and machine-translated, not written by real senders. Real messages vary more in dialect, spelling and code-switching. Before use, test on a sample of real messages.
- **Translation errors.** The checks cover numbers and place names only, so a mistranslated symptom or commodity word stays in the data. In one test message, the Yoruba translation of "diarrhea" does not use the usual term. The model learns the translator's choices, right or wrong.
- **Extraction is not triage.** A person should act on the record.

## Adding a schema or a language

1. Add a schema to `schemas()` in `pipeline/intake_schemas.py`: a list of fields, each an `enum`, `enum_list`, `int` or `bool`, with alternative names and an optional rule description.
2. For a new language, add a `REGION` entry (towns, crops, currency, price range) and set its row count in `N_TRAIN` / `N_TEST` in `pipeline/build_intake.py`.
3. Run `records`, `english`, `translate` and `build` (an Adaption API key is needed for the two Adaptive Data steps).

To continue training from this adapter:
- **On Adaption AutoScientist:** pass `warm_start={"hf_repo": "<this adapter's repo>"}`.
- **With open-source tools:** load it with PEFT and train further.
