# Where this model can be used: three case studies

This document looks at the three low-resource training languages where the adapter helped most: **Swahili**, **Yoruba** and **Kazakh**. For each one it covers:
- who is already deploying language models in that language;
- what those deployments need from a model;
- what our evaluation says the adapter fixes, and what it doesn't.

All model numbers are measured on Marco-Bench-MIF (541 prompts per language) with base Qwen3.5-4B and this adapter (pooled-v6), using identical greedy decoding. Per-rule numbers cover 17 to 120 prompts each, so treat single-rule changes under about 10 points as indicative only. The per-language totals rest on all 541 prompts.

## What the benchmark rules mean in practice

Marco-Bench-MIF checks rules a program can verify. Several of them correspond directly to requirements of real messaging and voice services:

| Benchmark rule family | Deployment requirement it stands for |
|---|---|
| `language:response_language` | Answer in the language the service or the user asked for, for example an English record of a Yoruba request |
| `length_constraints:*` | Fit an SMS or a voice prompt; stay under a word or sentence budget |
| `startend:*` | Wrap a quotation exactly; end with a fixed sign-off, disclaimer or "reply STOP" line |
| `detectable_format:*` (JSON, bullets, title) | Machine-readable output that the app, IVR or database can parse |
| `punctuation:no_comma`, `change_case:*` | Gateway and form constraints: no commas in CSV fields, capitals for headers |
| Truncation and loop rate | Runaway answers that never stop, which cost money per SMS segment and confuse users |

## 1. Swahili: SMS health and farm advice in Kenya and Tanzania

**Who is deploying.**
- **Health:** Jacaranda Health runs PROMPTS, a free two-way SMS service for pregnant and postpartum mothers. It answers questions with a language model (UlizaMama), works on basic phones, and routes the roughly 7% of messages it flags as urgent to a nurse. It is used at public clinics in 24 Kenyan counties, and NPR reports question volume rising from under 100 to 15,000 a day. An internal auditor model scores every draft before it is sent. ([Google showcase](https://developers.google.com/health-ai-developer-foundations/showcase/jacaranda-health), [NPR](https://www.npr.org/2026/09/17/nx-s1-5962840/artificial-intelligence-ai-chatbot-pregnancy-maternal-health))
- **Agriculture:** the AIEP initiative's Kenyan advisory pilots have the LLM draft an answer, machine-translate it into Swahili, and play it back as audio ([AIEP paper](https://arxiv.org/abs/2601.11537)). Digital Green's Farmer.Chat has its largest user base in Kenya; a Kenyan news report says it answers in English, with simplified Swahili still under development ([Farmer.Chat](https://arxiv.org/html/2409.08916v2), [Nation](https://nation.africa/kenya/climate/digital-tools-bridge-kenya-s-extension-gap-as-farmers-face-climate-shocks-11146338)).

**What these services need.** Answers generated in Swahili rather than translated from English, in a fixed shape: short, a set structure, an exact sign-off or safety line, and no runaway text.

**What the adapter changes in Swahili:**

| Measure | Base | Adapter |
|---|---|---|
| Requests where every rule is followed | 36.8% | **45.5%** |
| Rules followed (instruction level) | 66.9% | **72.1%** |
| "No commas" followed (n=66) | 27% | **53%** |
| Exact quotation wrapping (n=41) | 0% | **49%** |
| Capitals or lowercase on request (n=67) | 54% | **78%** |
| Answers that run to the length limit | 22.4% | 20.0% |

A real failure it fixes (Marco key 2239): asked to rewrite *"Nimetupa chuki yangu katika moto uwakao"* ("I have thrown my hatred into the burning fire") inside double quotes, base Qwen3.5-4B produced a quote mark followed by hundreds of 🔥 emoji until it hit the token limit. The adapter returns the sentence in quotes.

**What it does not fix, and what this means for a deployment.**
- Word and sentence limits got slightly *worse* in Swahili (words 75% to 70%, sentences 67% to 56%).
- "End with this exact phrase" dropped from 65% to 54%, and bullet counts from 32% to 26%. These rest on 26 to 53 prompts each.

So for SMS the adapter is a better **Swahili drafting model**, but the SMS length limit and any mandatory closing line must still be enforced in code. Content still needs the kind of review PROMPTS already does with its auditor model and nurses. Rule checks say nothing about medical correctness.

## 2. Yoruba: farm advice and services for about 50 million speakers in Nigeria

**Who is deploying.**
- **Farm advice:** AGROSYNC (DataSync Africa) added a Yoruba voice interface to its crop advisory ([Africa.com](https://africa.com/agriculture/nigerian-farmers-can-now-talk-to-their-crop-advisor-in-yoruba)). Crop2Cash runs an AI-assisted national agriculture hotline, citing CGIAR's estimate that 93% of Nigerian smallholders struggle to get reliable farming information ([GSMA](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/blog/ensuring-food-security-by-solving-the-agricultural-information-gap/)).
- **Small models are the bottleneck:** a builder of a Yoruba farming assistant reported that **Qwen3.5-2B could not handle Yoruba zero-shot: it produced repetition loops and confabulated vocabulary** ([AgbeTalk on Devpost](https://devpost.com/software/agbetalk)).
- **Little data:** a 2025 review describes Yorùbá as under-explored, with few datasets and models ([arXiv 2502.17364](https://arxiv.org/abs/2502.17364)).

**What these services need.** A model that can take a request in Yoruba and do what was asked. Often that means producing an English record for an extension officer, a form or a back office. It also has to stop when done instead of looping.

**What the adapter changes in Yoruba:**

| Measure | Base | Adapter |
|---|---|---|
| Requests where every rule is followed | 26.6% | **35.3%** |
| Rules followed (instruction level) | 40.5% | **53.0%** |
| Answers in the requested language (n=120, mostly "answer in English") | 36.7% | **69.2%** |
| English in capitals when asked (n=25) | 0% | **64%** |
| English in lowercase when asked (n=42) | 5% | **48%** |
| Numbered bullet lists with the requested count (n=31) | 26% | **42%** |
| Answers that run to the length limit | 25.3% | **17.4%** |
| Looping answers | 9.6% | **7.8%** |

The language result is the largest single change in the whole evaluation, and the one most relevant to deployments. Asked in Yoruba for an English answer, base Qwen3.5-4B fails almost two times in three; in the failures we read, it answered in Yoruba. The adapter gets it right more than two times in three.

**What it does not fix.** Format compliance is not answer quality. On key 1967 (ideas for using proverbs and traditional songs for community development, in English, lowercase, under 20 sentences), base answered at length in Yoruba with repeated points. The adapter answered with one correct English lowercase sentence: *"use local language and traditional music to build community identity and attract tourism."* It follows the request but is thin. The training-data audit found the same pattern: some answers satisfy the rules while skipping the substance. A 4B model's Yoruba knowledge is limited, and rule-following training does not add knowledge.

So the realistic Yoruba use is **structured intake**: turning a Yoruba request into a correctly shaped English or Yoruba record, a ticket or a summary for a human expert. It is not unsupervised advice.

## 3. Kazakh: public services that must run in the country

**Who is deploying.**
- **eGov GPT:** Kazakhstan has made 50 government services available through eGov GPT, with about 150 more planned by the end of 2026 ([gov.kz](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru)).
- **Data residency:** government employees cannot use AI models that process data on servers outside Kazakhstan ([gov.kz](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru)).
- **Kazakh-specific open models** exist, for example Sherkala-Chat (8B, adapted from Llama-3.1-8B) and ISSAI's KAZ-LLM ([Sherkala-Chat](https://arxiv.org/html/2503.01493v2), [KAZ-LLM](https://issai.nu.edu.kz/kazllm/)).

**What these services need.** Models that run on hardware inside the country, and outputs that service back-ends can use: JSON, fixed fields, exact quotations of official text, sentence budgets.

**What the adapter changes in Kazakh:**

| Measure | Base | Adapter |
|---|---|---|
| Requests where every rule is followed | 47.5% | **50.6%** |
| Rules followed (instruction level) | 63.0% | **68.5%** |
| Exact quotation wrapping (n=41) | 22% | **59%** |
| Sentence limits (n=52) | 50% | **60%** |
| P.S. / required postscript (n=26) | 81% | **96%** |
| Valid JSON when asked (n=17) | 76% | **82%** |
| Answers in the requested language (n=121) | 76% | **81%** |

The overall gain is smaller than for Swahili or Yoruba. The relevant point is the **method**. The adapter is a 85 MB LoRA on a 4B open model, and we ran every evaluation with it in about 17 GB of GPU memory on one card. The pipeline that made it needs only a rule checker and Adaptive Data, not human labels. It could be pointed at an in-country Kazakh model such as Sherkala-Chat with the same recipe.

## Summary: where to use it, and where not yet

| Use | Status | Why |
|---|---|---|
| Drafting Swahili or Yoruba messages with a required shape (quotes, case, no commas, bullets) | **Ready, with review** | Clear gains on these rules; fewer runaway answers |
| Taking a Yoruba request and producing an English record | **Ready, with review** | Language compliance 37% to 69% |
| Structured output (JSON, fixed fields) in Kazakh | **Ready, with review** | Modest gains; validate the JSON in code |
| SMS length limits, mandatory closing lines | **Enforce in code** | Length and end-phrase rules did not improve in Swahili or Yoruba |
| Unsupervised health or farm advice | **Not this model alone** | Rule-following is not correctness; content can be thin. Pair it with retrieval from vetted sources and human escalation, as PROMPTS and UlangiziAI do |
| Bengali | **Fix first** | Runaway answers rose from 9% to 24% |

## Sources

- Jacaranda Health PROMPTS / UlizaMama: [Google Health AI showcase](https://developers.google.com/health-ai-developer-foundations/showcase/jacaranda-health), [NPR, 2026-09-17](https://www.npr.org/2026/09/17/nx-s1-5962840/artificial-intelligence-ai-chatbot-pregnancy-maternal-health), [IDRC](https://idrc-crdi.ca/en/stories/technology-support-maternity)
- Kenya agriculture: [AIEP initiative, arXiv 2601.11537](https://arxiv.org/abs/2601.11537), [Farmer.Chat, arXiv 2409.08916](https://arxiv.org/html/2409.08916v2), [Nation Africa](https://nation.africa/kenya/climate/digital-tools-bridge-kenya-s-extension-gap-as-farmers-face-climate-shocks-11146338), [NVIDIA on UlangiziAI](https://developer.nvidia.com/blog/ai-chatbot-delivers-multilingual-support-to-african-farmers)
- Nigeria / Yoruba: [Africa.com on AGROSYNC](https://africa.com/agriculture/nigerian-farmers-can-now-talk-to-their-crop-advisor-in-yoruba), [GSMA on Crop2Cash](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-for-development/blog/ensuring-food-security-by-solving-the-agricultural-information-gap/), [AgbeTalk (Devpost)](https://devpost.com/software/agbetalk), [arXiv 2502.17364](https://arxiv.org/abs/2502.17364)
- Kazakhstan: [gov.kz on eGov GPT](https://www.gov.kz/memleket/entities/mfa-geneva/press/news/details/1283525?lang=ru), [Sherkala-Chat, arXiv 2503.01493](https://arxiv.org/html/2503.01493v2), [ISSAI KAZ-LLM](https://issai.nu.edu.kz/kazllm/)

Deployment facts are as reported by these sources and were not independently verified. Model numbers come from `results/qwen35-4b-base-g035` and `results/qwen35-4b-mif-pooled-v6` in this repository.
