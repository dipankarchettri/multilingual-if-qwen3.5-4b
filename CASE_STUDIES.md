# Deployment context: Swahili, Yoruba and Kazakh

This document relates the measured changes to the needs of existing language-model services. It covers the three training languages with the lowest base-model scores on Marco-Bench-MIF: Yoruba (0.266), Swahili (0.368) and Kazakh (0.475). For each language it records:
- published deployments that use language models in that language;
- the output requirements those deployments describe;
- what the evaluation shows changing, and what it shows not changing.

Model numbers compare base Qwen3.5-4B with the pooled-v6 adapter on Marco-Bench-MIF (541 prompts per language), under identical greedy decoding. Per-rule figures rest on 17 to 120 prompts each, so differences under about 10 points are within noise. Per-language totals use all 541 prompts. Deployment facts are as reported by the cited sources and were not independently verified.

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
| Requests with every rule followed | 36.8% | 45.5% |
| Rules followed (instruction level) | 66.9% | 72.1% |
| No commas (n=66) | 27% | 53% |
| Exact quotation wrapping (n=41) | 0% | 49% |
| Capitals or lowercase on request (n=67) | 54% | 78% |
| Word limits (n=53) | 75% | 70% |
| Sentence limits (n=52) | 67% | 56% |
| Fixed closing phrase (n=26) | 65% | 54% |
| Numbered bullets with the requested count (n=31) | 32% | 26% |
| Answers reaching the length limit | 22.4% | 20.0% |
| Looping answers | 9.2% | 9.4% |

Example (key 2239): asked to restate *"Nimetupa chuki yangu katika moto uwakao"* ("I have thrown my hatred into the burning fire") inside double quotes, the base model output a quote mark followed by repeated 🔥 emoji until the token limit. The adapter output the sentence in quotes.

**Reading.** Format rules such as punctuation, quotation and letter case improved. Length, closing-phrase and bullet-count rules did not; the measured changes are downward but within noise. For SMS use, length limits and required closing text would still need to be enforced outside the model. The checks measure rule compliance only, not medical or agronomic correctness.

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
| Requests with every rule followed | 26.6% | 35.3% |
| Rules followed (instruction level) | 40.5% | 53.0% |
| Answer in the requested language (n=120; mostly "answer in English") | 36.7% | 69.2% |
| English capitals when asked (n=25) | 0% | 64% |
| English lowercase when asked (n=42) | 5% | 48% |
| Numbered bullets with the requested count (n=31) | 26% | 42% |
| Word limits (n=52) | 56% | 54% |
| Fixed closing phrase (n=26) | 27% | 31% |
| Answers reaching the length limit | 25.3% | 17.4% |
| Looping answers | 9.6% | 7.8% |

**Example of the main limitation (key 1967).** The request asks for ideas for using proverbs and traditional songs for community development, in English, lowercase, in under 20 sentences. The base model answered at length in Yoruba, repeating points. The adapter answered in one English lowercase sentence: *"use local language and traditional music to build community identity and attract tourism."* That answer complies with every rule but has little content. The training-data audit found the same pattern of rule-compliant answers with thin substance.

**Reading.** Language and format compliance improved substantially, and runaway answers became less frequent. Content quality is limited by the base model's knowledge of Yoruba, which rule-following training does not add. The better-supported use is turning a Yoruba request into a structured record or summary for a person to act on, rather than giving advice without review. See [Structured intake](#structured-intake-follow-up) below.

## 3. Kazakh

**Published deployments and context.**
- **eGov GPT:** Kazakhstan reports 50 government services available through it, with about 150 more planned by the end of 2026 ([gov.kz](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru)).
- **Data residency:** the same source states that government employees cannot use AI models that process data on servers outside Kazakhstan.
- **Kazakh open models:** Sherkala-Chat (8B, adapted from Llama-3.1-8B) and ISSAI's KAZ-LLM ([arXiv 2503.01493](https://arxiv.org/html/2503.01493v2), [ISSAI](https://issai.nu.edu.kz/kazllm/)).

**Described requirements.** Models that run on in-country hardware, and outputs that service back-ends can use, such as JSON, fixed fields and exact quotation.

**Measured changes (base → adapter):**

| Measure | Base | Adapter |
|---|---|---|
| Requests with every rule followed | 47.5% | 50.6% |
| Rules followed (instruction level) | 63.0% | 68.5% |
| Exact quotation wrapping (n=41) | 22% | 59% |
| Sentence limits (n=52) | 50% | 60% |
| Required postscript (n=26) | 81% | 96% |
| Valid JSON when asked (n=17) | 76% | 82% |
| Answer in the requested language (n=121) | 76% | 81% |
| Answers reaching the length limit | 7.9% | 7.6% |

**Reading.** Gains are smaller than for Swahili and Yoruba. The adapter is 85 MB on a 4B open model and was evaluated on one GPU in about 17 GB of memory. The data pipeline needs a rule checker and Adaptive Data, not human labels, so it could also be applied to an in-country Kazakh model.

## Summary

| Use | Assessment | Basis |
|---|---|---|
| Drafting Swahili or Yoruba text with format requirements (quotation, case, punctuation, bullets) | Usable with review | Improved on these rules; fewer runaway answers in Yoruba |
| Yoruba request to English record | Usable with review | Requested-language compliance 37% to 69% |
| Structured output (JSON) in Kazakh | Usable with validation | Small improvement; JSON should be validated in code |
| SMS length limits, required closing text | Enforce outside the model | No improvement in Swahili or Yoruba |
| Health or farm advice without review | Not supported | Rule compliance does not measure correctness; content can be thin |
| Bengali | Known regression | Answers reaching the length limit rose from 9% to 24% |

## Structured intake (follow-up)

Because the Yoruba limitation is knowledge rather than compliance, a follow-up adapter was trained for structured intake: extracting a free-text message into JSON fields given in the prompt. In that task the needed information is in the message itself. Its design, data and results are described in [INTAKE.md](INTAKE.md).

## Sources

- Jacaranda Health PROMPTS / UlizaMama: [Google Health AI showcase](https://developers.google.com/health-ai-developer-foundations/showcase/jacaranda-health), [NPR, 2026-09-17](https://www.npr.org/2026/09/17/nx-s1-5962840/artificial-intelligence-ai-chatbot-pregnancy-maternal-health), [IDRC](https://idrc-crdi.ca/en/stories/technology-support-maternity)
- Kenya agriculture: [AIEP initiative, arXiv 2601.11537](https://arxiv.org/abs/2601.11537), [Farmer.Chat, arXiv 2409.08916](https://arxiv.org/html/2409.08916v2), [Nation Africa](https://nation.africa/kenya/climate/digital-tools-bridge-kenya-s-extension-gap-as-farmers-face-climate-shocks-11146338), [NVIDIA on UlangiziAI](https://developer.nvidia.com/blog/ai-chatbot-delivers-multilingual-support-to-african-farmers)
- Nigeria / Yoruba: [Africa.com on AGROSYNC](https://africa.com/agriculture/nigerian-farmers-can-now-talk-to-their-crop-advisor-in-yoruba), [GSMA on Crop2Cash](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/blog/ensuring-food-security-by-solving-the-agricultural-information-gap/), [AgbeTalk (Devpost)](https://devpost.com/software/agbetalk), [arXiv 2502.17364](https://arxiv.org/abs/2502.17364)
- Kazakhstan: [gov.kz on eGov GPT](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru), [Sherkala-Chat, arXiv 2503.01493](https://arxiv.org/html/2503.01493v2), [ISSAI KAZ-LLM](https://issai.nu.edu.kz/kazllm/)

Model numbers: `results/qwen35-4b-base-g035` and `results/qwen35-4b-mif-pooled-v6` in this repository.
