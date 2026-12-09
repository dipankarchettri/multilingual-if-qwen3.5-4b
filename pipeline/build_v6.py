"""v6: rejection sampling for the constraint types v4 never saw (the fix for v5).

v5 attached rules that the existing answer already met, which taught the model to ignore them. Here each
new rule is set so the existing pooled-v4 answer would FAIL it (a word it used is forbidden, a word it lacks
is required, counts it misses), the pooled-v4 model writes 4 new answers, and only answers that pass every
check are kept. So every kept answer was shaped by its rule.

  .venv-tools/bin/python pipeline/build_v6.py prompts [n]   -> data/v6/prompts.jsonl
  (GPU) .venv-vllm/bin/python pipeline/distill_generate.py --prompts data/v6/prompts.jsonl --own-prompts \
        --lora models/qwen35-4b-mif-pooled-v4 --out data/v6/samples.jsonl --n 4 --gpu-mem 0.30
  .venv-tools/bin/python pipeline/build_v6.py select         -> data/train/pooled-v6.{jsonl,csv}
"""
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v5 import CONFLICTS, IDS, LATIN, Builder, safe, words  # noqa: E402
from distill_select import ok  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T, D = ROOT / "data" / "train", ROOT / "data" / "v6"
WEIGHTS = {"repeat": 20, "kwfreq": 18, "forbidden": 16, "letter": 18, "kwexist": 14, "nth": 14}
PDF, NP = collections.defaultdict(collections.Counter), collections.Counter()
# rules that can never hold once the request is copied into the answer
NO_REPEAT = {"startend:quotation", "detectable_format:json_format", "change_case:english_lowercase",
             "change_case:english_capital", "language:response_language", "detectable_format:title"}


def make(b, r, typ, rng):
    """(template key, values, kwargs) for a rule the pooled-v4 answer does NOT satisfy, or None."""
    c, p = r["completion"], r["prompt"]
    alang = "en" if r["kind"] == "cross" else r["lang"]
    ptop = [w for w in dict.fromkeys(words(p, r["lang"])) if safe(w) and b.content(w, r["lang"])
            and PDF[r["lang"]][w.lower()] <= 0.01 * NP[r["lang"]]]  # task words, not rule boilerplate
    if r["kind"] == "cross" and typ in ("kwexist", "kwfreq", "nth"):
        return None  # the answer is English; prompt words are not
    if typ == "repeat":
        if NO_REPEAT & set(r["instruction_id_list"]) or ("punctuation:no_comma" in r["instruction_id_list"]
                                                          and any(x in p for x in (",", "，", "،"))):
            return None
        return IDS[typ], {}, {"prompt_to_repeat": p}
    if typ == "kwexist":
        miss = [w for w in ptop if not re.search(w, c, flags=re.IGNORECASE)]
        if not miss:
            return None
        w = rng.choice(miss)
        return IDS[typ], {"W": w}, {"keywords": [w]}
    if typ == "kwfreq":
        if not ptop:
            return None
        w = rng.choice(ptop)
        n = len(re.findall(w, c, flags=re.IGNORECASE))
        if n >= 3 and rng.random() < 0.4:
            rel, f = "less than", rng.randint(1, n - 1)
        else:
            rel, f = "at least", max(2, n + rng.randint(1, 3))
        return f"{IDS[typ]}:{rel}", {"W": w, "N": f}, {"keyword": w, "frequency": f, "relation": rel}
    if typ == "forbidden":
        used = [w for w in dict.fromkeys(words(c, alang)) if safe(w) and b.content(w, alang)
                and re.search(r"\b" + w + r"\b", c, flags=re.IGNORECASE)]
        top = [w for w in used if w.lower() in p.lower()]
        pool = top or used
        if not pool:
            return None
        w = rng.choice(pool)
        return IDS[typ], {"W": w}, {"forbidden_words": [w]}
    if typ == "letter":
        if alang not in LATIN:
            return None  # Latin letters in other scripts: Marco's checks there are mostly trivial or random
        low = c.lower()
        cnt = {ch: low.count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"}
        if rng.random() < 0.5:
            mid = [k for k, v in cnt.items() if 4 <= v <= 30]
            if not mid:
                return None
            ch = rng.choice(mid)
            rel, f = "less than", max(1, cnt[ch] - rng.randint(2, max(2, cnt[ch] // 2)))
        else:
            ch = rng.choice([k for k, v in cnt.items() if v >= 1] or ["e"])
            rel = "at least"
            f = min([x for x in (3, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60) if x > cnt[ch]] or [cnt[ch] + 10])
        return f"{IDS[typ]}:{rel}", {"L": ch, "N": f}, {"letter": ch, "let_frequency": f, "let_relation": rel}
    if typ == "nth":
        if not ptop:
            return None
        n_now = sum(1 for x in re.split(r"\n\n", c) if x.strip())
        n = rng.choice([k for k in (2, 3, 4, 5) if k != n_now])
        m = rng.randint(1, n)
        w = rng.choice(ptop)
        return IDS[typ], {"N": n, "M": m, "W": w}, {"num_paragraphs": n, "nth_paragraph": m, "first_word": w}
    raise ValueError(typ)


def prompts(n_total):
    rng = random.Random("v6-prompts-20261209")
    rows = [json.loads(l) for l in open(T / "pooled-v4.jsonl")]
    tpl = json.loads((ROOT / "data" / "v5" / "templates.json").read_text())
    b = Builder(rows, tpl, {}, rng)
    for r in rows:
        NP[r["lang"]] += 1
        PDF[r["lang"]].update({w.lower() for w in words(r["prompt"], r["lang"])})
    order = rows[:]
    rng.shuffle(order)
    quota = {t: round(n_total * w / sum(WEIGHTS.values())) for t, w in WEIGHTS.items()}
    used, out = set(), []
    for typ, q in quota.items():
        got = 0
        for r in order:
            if got >= q:
                break
            k = r["row_id"] + r["lang"] + r["arm"]
            iid = IDS[typ]
            if k in used or iid in r["instruction_id_list"] or (typ != "repeat" and any(
                    iid in CONFLICTS.get(x, ()) or x in CONFLICTS.get(iid, ()) for x in r["instruction_id_list"])):
                continue
            m = make(b, r, typ, rng)
            if not m:
                continue
            key, vals, kw = m
            text = b.template(r["lang"], key, **vals)
            if not text:
                continue
            sep = "\n\n" if "\n" in r["prompt"] else " "
            before = typ != "repeat" and rng.random() < 0.25
            prompt = f"{text}{sep}{r['prompt']}" if before else f"{r['prompt']}{sep}{text}"
            used.add(k)
            out.append(dict(r, row_id=f"{r['row_id']}-v6", prompt=prompt, instruction_id_list=r["instruction_id_list"]
                            + [iid], kwargs=r["kwargs"] + [kw], v6_type=typ, source="v6-pending"))
            got += 1
        print(f"{typ}: {got}/{q}", flush=True)
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "prompts.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"{len(out)} prompts -> {D / 'prompts.jsonl'}")


def select():
    rows = [json.loads(l) for l in open(D / "prompts.jsonl")]
    samples = {}
    for l in open(D / "samples.jsonl"):
        d = json.loads(l)
        samples[d["prompt"]] = d["samples"]
    keep, stat = [], collections.defaultdict(lambda: [0, 0])
    for r in rows:
        good = [s["text"] for s in samples.get(r["prompt"], []) if ok(r, s["text"], s["finish_reason"])]
        stat[r["v6_type"]][0] += bool(good)
        stat[r["v6_type"]][1] += 1
        if good:
            rng = random.Random(f"v6-{r['lang']}-{r['row_id']}")
            keep.append(dict(r, completion=rng.choice(good), source="v6_v4_sample"))
    for t, (a, n) in stat.items():
        print(f"{t}: {a}/{n} prompts with a passing answer", flush=True)
    base = [json.loads(l) for l in open(T / "pooled-v4.jsonl")]
    allr = base + keep
    random.Random("v6-shuffle").shuffle(allr)
    with open(T / "pooled-v6.jsonl", "w") as f:
        for x in allr:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(T / "pooled-v6.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows([[x["prompt"], x["completion"]] for x in allr])
    print(f"kept {len(keep)}; pooled-v6 {len(allr)} rows; by lang {dict(collections.Counter(x['lang'] for x in keep))}")


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        prompts(int(sys.argv[2]) if len(sys.argv) > 2 else 4800)
    else:
        select()
