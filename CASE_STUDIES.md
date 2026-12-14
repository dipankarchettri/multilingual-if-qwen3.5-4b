# Deployment context: Swahili, Yoruba and Kazakh

This document relates the measured changes to the needs of existing language-model services. It covers the three training languages with the lowest base-model scores on Marco-Bench-MIF: Yoruba (0.266), Swahili (0.368) and Kazakh (0.475). For each language it records:
- published deployments that use language models in that language;
- the output requirements those deployments describe;
- what the evaluation shows changing, and what it shows not changing.

Model numbers compare base Qwen3.5-4B with the released adapter (v7: supervised fine-tuning, then DPO) on Marco-Bench-MIF (541 prompts per language), under identical greedy decoding. Per-rule figures rest on 17 to 120 prompts each, so differences under about 10 points are within noise. Per-language totals use all 541 prompts. Deployment facts are as reported by the cited sources and were not independently verified.

## Benchmark rules and service requirements

Marco-Bench-MIF checks rules that a program can verify. Several rule families correspond to requirements of messaging and voice services:

| Benchmark rule family | Corresponding service requirement |
|---|---|
| `language:response_language` | Answer in the language requested, for example an English record of a Yoruba request |
| `length_constraints:*` | Fit an SMS or voice prompt; respect a word or sentence budget |
| `startend:*` | Quote text exactly; end with a fixed sign-off or disclaimer |
| `detectable_format:*` (JSON, bullets, title) | Output that an application or database can parse |
| `punctuation:no_comma`, `change_case:*` | Gateway and form constraints |
| Truncation and loop rate | Answers that do not stop, which add cost per SMS segment |

## 1. Swahili

**Published deployments.**
- **Maternal health by SMS:** Jacaranda Health runs PROMPTS, a free two-way SMS service for pregnant and postpartum mothers, with a language model (UlizaMama). It works on basic phones and routes the roughly 7% of messages flagged as urgent to a nurse. It operates at public clinics in 24 Kenyan counties; NPR reports question volume rising from under 100 to 15,000 a day. An auditor model scores each draft before sending. ([Google showcase](https://developers.google.com/health-ai-developer-foundations/showcase/jacaranda-health), [NPR](https://www.npr.org/2026/09/17/nx-s1-5962840/artificial-intelligence-ai-chatbot-pregnancy-maternal-health))
- **Farm advice, AIEP:** the initiative's Kenyan pilots have the LLM draft an answer, machine-translate it into Swahili and return it as audio ([arXiv 2601.11537](https://arxiv.org/abs/2601.11537)).
- **Farm advice, Farmer.Chat:** Digital Green's service has its largest user base in Kenya. A Kenyan news report says it answers in English, with simplified Swahili in development ([arXiv 2409.08916](https://arxiv.org/html/2409.08916v2), [Nation](https://nation.africa/kenya/climate/digital-tools-bridge-kenya-s-extension-gap-as-farmers-face-climate-shocks-11146338)).

**Described requirements.** Short answers within SMS limits, a fixed structure, required safety or closing text, and no runaway output.

**Measured changes (base → adapter):**

| Measure | Base | Adapter |
|---|---|---|
| Requests with every rule followed | 36.8% | 54.5% |
| Rules followed (instruction level) | 66.9% | 76.9% |
| No commas (n=66) | 27% | 61% |
| Exact quotation wrapping (n=41) | 0% | 63% |
| Capitals or lowercase on request (n=67) | 54% | 82% |
| Fixed closing phrase (n=26) | 65% | 77% |
| Word limits (n=53) | 75% | 74% |
| Sentence limits (n=52) | 67% | 63% |
| Numbered bullets with the requested count (n=31) | 32% | 29% |
| Answers reaching the length limit | 22.4% | 16.8% |
| Looping answers | 9.2% | 7.0% |

Example (key 2239): asked to restate *"Nimetupa chuki yangu katika moto uwakao"* ("I have thrown my hatred into the burning fire") inside double quotes, the base model output a quote mark followed by repeated 🔥 emoji until the token limit. The adapter output the sentence in quotes.

**Reading.** Format rules such as punctuation, quotation, letter case and closing phrases improved, and runaway answers fell. Word, sentence and bullet-count limits did not change beyond noise. For SMS use, length limits would still need to be enforced outside the model. The checks measure rule compliance only, not medical or agronomic correctness.

## 2. Yoruba

**Published deployments and context.**
- **AGROSYNC:** DataSync Africa added a Yoruba voice interface to its crop advisory ([Africa.com](https://africa.com/agriculture/nigerian-farmers-can-now-talk-to-their-crop-advisor-in-yoruba)).
- **Crop2Cash:** runs an AI-assisted national agriculture hotline. GSMA cites a CGIAR estimate that 93% of Nigerian smallholders struggle to access reliable farming information ([GSMA](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/blog/ensuring-food-security-by-solving-the-agricultural-information-gap/)).
- **AgbeTalk:** a hackathon project. Its builder reported that Qwen3.5-2B produced repetition loops and invented vocabulary in Yoruba zero-shot ([AgbeTalk](https://devpost.com/software/agbetalk)).
- **Research context:** a 2025 review describes Yorùbá, spoken by about 50 million people, as under-served by datasets and models ([arXiv 2502.17364](https://arxiv.org/abs/2502.17364)).

**Described requirements.** Understanding requests made in Yoruba, answering in the requested language (often English for records or officials), and stopping when done.

**Measured changes (base → adapter):**

| Measure | Base | Adapter |
|---|---|---|
| Requests with every rule followed | 26.6% | 43.3% |
| Rules followed (instruction level) | 40.5% | 59.1% |
| Answer in the requested language (n=120; mostly "answer in English") | 36.7% | 74.2% |
| English capitals when asked (n=25) | 0% | 80% |
| English lowercase when asked (n=42) | 5% | 67% |
| Numbered bullets with the requested count (n=31) | 26% | 42% |
| Fixed closing phrase (n=26) | 27% | 46% |
| Word limits (n=52) | 56% | 63% |
| Answers reaching the length limit | 25.3% | 15.7% |
| Looping answers | 9.6% | 6.8% |

**Example of the main limitation (key 1967).** The request asks for ideas for using proverbs and traditional songs for community development, in English, lowercase, in under 20 sentences. The base model answered at length in Yoruba, repeating points. The first-stage adapter (v6) answered in one English lowercase sentence, *"use local language and traditional music to build community identity and attract tourism."*: compliant, but with little content. The released adapter (v7) gives several relevant points in English lowercase, for example *"engage elders and cultural leaders to validate the relevance of the project"*. The training-data audit still found rule-compliant answers with thin substance in the training data, so content needs checking.

**Reading.** Language and format compliance improved substantially, and runaway answers became less frequent. Content quality is still limited by the base model's knowledge of Yoruba, which rule-following training does not add. The better-supported use is turning a Yoruba request into a structured record or summary for a person to act on, rather than giving advice without review. See [Structured intake](#structured-intake-follow-up) below.

## 3. Kazakh

**Published deployments and context.**
- **eGov GPT:** Kazakhstan reports 50 government services available through it, with about 150 more planned by the end of 2026 ([gov.kz](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru)).
- **Data residency:** the same source states that government employees cannot use AI models that process data on servers outside Kazakhstan.
- **Kazakh open models:** Sherkala-Chat (8B, adapted from Llama-3.1-8B) and ISSAI's KAZ-LLM ([arXiv 2503.01493](https://arxiv.org/html/2503.01493v2), [ISSAI](https://issai.nu.edu.kz/kazllm/)).

**Described requirements.** Models that run on in-country hardware, and outputs that service back-ends can use, such as JSON, fixed fields and exact quotation.

**Measured changes (base → adapter):**

| Measure | Base | Adapter |
|---|---|---|
| Requests with every rule followed | 47.5% | 56.4% |
| Rules followed (instruction level) | 63.0% | 72.3% |
| Exact quotation wrapping (n=41) | 22% | 68% |
| Sentence limits (n=52) | 50% | 69% |
| No commas (n=66) | 61% | 89% |
| Required postscript (n=26) | 81% | 96% |
| Valid JSON when asked (n=17) | 76% | 82% |
| Answer in the requested language (n=121) | 76% | 80% |
| Answers reaching the length limit | 7.9% | 6.7% |

**Reading.** Gains are smaller than for Swahili and Yoruba in relative terms. The adapter is 85 MB on a 4B open model and was evaluated on one GPU in about 17 GB of memory. The data pipeline needs a rule checker and Adaptive Data, not human labels, so it could also be applied to an in-country Kazakh model.

## Summary

| Use | Assessment | Basis |
|---|---|---|
| Drafting Swahili or Yoruba text with format requirements (quotation, case, punctuation, closing phrase) | Usable with review | Improved on these rules; fewer runaway answers |
| Yoruba request to English record | Usable with review | Requested-language compliance 37% to 74% |
| Structured output (JSON) in Kazakh | Usable with validation | Small improvement; JSON should be validated in code |
| SMS length limits | Enforce outside the model | Word and sentence limits unchanged in Swahili; modest in Yoruba |
| Health or farm advice without review | Not supported | Rule compliance does not measure correctness; content can be thin |
| Bengali | Known regression | Looping answers rose from 4.8% to 15.9% |

## Structured intake (follow-up)

Because the Yoruba limitation is knowledge rather than compliance, a follow-up adapter was trained for structured intake: extracting a free-text message into JSON fields given in the prompt. In that task the needed information is in the message itself. On 51 Yoruba test messages, field accuracy rose from 0.745 (base) to 0.876 with the intake adapter, and fully correct records from 16% to 43%. The messages are machine-translated, so results on real messages are not measured. The intake adapter is weaker at general instruction following than v7. Details: [INTAKE.md](INTAKE.md).

## Sources

- Jacaranda Health PROMPTS / UlizaMama: [Google Health AI showcase](https://developers.google.com/health-ai-developer-foundations/showcase/jacaranda-health), [NPR, 2026-09-17](https://www.npr.org/2026/09/17/nx-s1-5962840/artificial-intelligence-ai-chatbot-pregnancy-maternal-health), [IDRC](https://idrc-crdi.ca/en/stories/technology-support-maternity)
- Kenya agriculture: [AIEP initiative, arXiv 2601.11537](https://arxiv.org/abs/2601.11537), [Farmer.Chat, arXiv 2409.08916](https://arxiv.org/html/2409.08916v2), [Nation Africa](https://nation.africa/kenya/climate/digital-tools-bridge-kenya-s-extension-gap-as-farmers-face-climate-shocks-11146338), [NVIDIA on UlangiziAI](https://developer.nvidia.com/blog/ai-chatbot-delivers-multilingual-support-to-african-farmers)
- Nigeria / Yoruba: [Africa.com on AGROSYNC](https://africa.com/agriculture/nigerian-farmers-can-now-talk-to-their-crop-advisor-in-yoruba), [GSMA on Crop2Cash](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/blog/ensuring-food-security-by-solving-the-agricultural-information-gap/), [AgbeTalk (Devpost)](https://devpost.com/software/agbetalk), [arXiv 2502.17364](https://arxiv.org/abs/2502.17364)
- Kazakhstan: [gov.kz on eGov GPT](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru), [Sherkala-Chat, arXiv 2503.01493](https://arxiv.org/html/2503.01493v2), [ISSAI KAZ-LLM](https://issai.nu.edu.kz/kazllm/)

Model numbers: `results/qwen35-4b-base-g035` and `results/qwen35-4b-mif-dpo-v7` in this repository (v6 numbers: `results/qwen35-4b-mif-pooled-v6`).
