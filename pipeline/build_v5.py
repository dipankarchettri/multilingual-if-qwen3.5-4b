"""v5 training set: pooled-v4 plus about 4,000 retrofit rows that teach constraint types v4 never saw.

Retrofit: take a pooled-v4 row whose answer already passes its checks, add ONE new constraint whose
parameters are read off that answer (so the answer satisfies it by construction), write the constraint
with a translated v5 template (pipeline/v5_templates.py, train split only), and re-verify every
constraint with the Marco checker. Rows that fail verification are dropped. No new sampling.

New types: repeat_prompt (answer = request + blank line + answer), keywords:existence/frequency,
forbidden_words (a topical word other samples used but this answer avoids), letter_frequency (a-z only:
the checker replaces any other letter with a random one), nth_paragraph_first_word.
Wording variety for trained types (option B): no_comma, number_words, number_sentences, quotation.

  .venv-tools/bin/python pipeline/build_v5.py [n_extra]
Writes data/train/v5-extra.jsonl and data/train/pooled-v5.{jsonl,csv}.
"""
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

import regex

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ifcheck import instructions_registry, verify  # noqa: E402
import instructions_util  # noqa: E402  (on sys.path via ifcheck)

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "train"
CONFLICTS = instructions_registry.INSTRUCTION_CONFLICTS
COMMAS = (",", "，", "،")
LATIN = {"en", "sw", "yo", "pl", "tr"}
WEIGHTS = {"repeat": 18, "kwfreq": 14, "forbidden": 13, "letter": 12, "kwexist": 10, "nth": 8,
           "no_comma": 6, "words": 6, "sentences": 7, "quotation": 6}
IDS = {"repeat": "combination:repeat_prompt", "kwfreq": "keywords:frequency", "forbidden": "keywords:forbidden_words",
       "letter": "keywords:letter_frequency", "kwexist": "keywords:existence",
       "nth": "length_constraints:nth_paragraph_first_word", "no_comma": "punctuation:no_comma",
       "words": "length_constraints:number_words", "sentences": "length_constraints:number_sentences",
       "quotation": "startend:quotation"}
PUNCT = ".,?!:;'\"-—()[]{}、。，；：“”‘’《》（）【】؟،؛«»„…·*#"


def words(text, lang):
    if lang == "ja":
        return re.findall(r"[\u30A0-\u30FF]{2,10}|[\u4E00-\u9FFF]{2,4}", text)
    toks = regex.findall(r"\p{L}[\p{L}\p{M}]*", text)  # keep vowel signs (bn) and tone marks (yo)
    lo = 2 if lang == "ko" else 3 if lang in {"ar", "ur", "bn"} else 4
    return [t for t in toks if lo <= len(t) <= 20]


def safe(w):
    return re.escape(w) == w


class Builder:
    def __init__(self, rows, templates, samples, rng):
        self.rng, self.tpl, self.samples = rng, templates, samples
        self.df = collections.defaultdict(collections.Counter)
        self.nlang = collections.Counter()
        for r in rows:
            lang = self.ans_lang(r)
            self.nlang[lang] += 1
            self.df[lang].update({w.lower() for w in words(r["completion"], lang)})

    def ans_lang(self, r):
        return "en" if r["kind"] == "cross" else r["lang"]

    def content(self, w, lang):
        lo = 2 if lang in {"ko", "ja"} else 3 if lang in {"ar", "ur", "bn"} else 5
        return len(w) >= lo and self.df[lang][w.lower()] < 0.05 * max(self.nlang[lang], 1)

    def template(self, lang, key, **vals):
        opts = [t for t in self.tpl.get(lang, {}).get(key, {}).get("train", []) if t]
        if not opts:
            return None
        t = self.rng.choice(opts)
        for k, v in vals.items():
            t = t.replace("{" + k + "}", str(v))
        return t

    def topical(self, r, lang):
        c = r["completion"]
        cands = {w for w in words(c, lang) if w.lower() in r["prompt"].lower() and safe(w) and self.content(w, lang)}
        return sorted(cands)

    def make(self, r, typ):
        """Return (constraint text, kwargs, new completion) or None."""
        rng, c, p, lang = self.rng, r["completion"], r["prompt"], r["lang"]
        alang = self.ans_lang(r)
        if typ == "repeat":
            return self.template(lang, IDS[typ]), {"prompt_to_repeat": p}, p + "\n\n" + c
        if typ == "kwexist":
            cands = self.topical(r, alang)
            if not cands:
                return None
            w = rng.choice(cands)
            return self.template(lang, IDS[typ], W=w), {"keywords": [w]}, c
        if typ == "kwfreq":
            cands = self.topical(r, alang)
            if not cands:
                return None
            w = rng.choice(cands)
            n = len(re.findall(w, c, flags=re.IGNORECASE))
            if n >= 2 and rng.random() < 0.7:
                rel, f = "at least", max(2, n - rng.choice([0, 0, 1]))
            else:
                rel, f = "less than", n + rng.randint(1, 2)
            return (self.template(lang, f"{IDS[typ]}:{rel}", W=w, N=f),
                    {"keyword": w, "frequency": f, "relation": rel}, c)
        if typ == "forbidden":
            other = " ".join(s for s in self.samples.get(p, []) if s != c)
            cands = [w for w in set(words(other, alang)) if safe(w) and self.content(w, alang)
                     and w.lower() not in c.lower()]
            top = [w for w in cands if w.lower() in p.lower()]
            pool = sorted(top or cands)
            if not pool:
                return None
            w = rng.choice(pool)
            return self.template(lang, IDS[typ], W=w), {"forbidden_words": [w]}, c
        if typ == "letter":
            low = c.lower()
            latin_ans = alang in LATIN
            cnt = {ch: low.count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"}
            if latin_ans and rng.random() < 0.5:  # at least: a round number the answer reaches
                ch = rng.choice([k for k, v in cnt.items() if v >= 3] or [None])
                if not ch:
                    return None
                rel = "at least"
                f = max([x for x in (3, 5, 8, 10, 12, 15, 20, 25, 30, 40) if x <= cnt[ch]])
            else:  # less than: a letter this answer uses rarely (Latin letters in other scripts too)
                rare = [k for k, v in cnt.items() if v <= 12]
                if not rare:
                    return None
                ch, rel = rng.choice(rare), "less than"
                f = cnt[ch] + rng.randint(1, 3)
            return (self.template(lang, f"{IDS[typ]}:{rel}", L=ch, N=f),
                    {"letter": ch, "let_frequency": f, "let_relation": rel}, c)
        if typ == "nth":
            paras = re.split(r"\n\n", c)
            n = sum(1 for x in paras if x.strip())
            if not 2 <= n <= 8 or n != len(paras):
                return None
            m = rng.randint(1, n)
            first = paras[m - 1].strip().strip(PUNCT)
            mt = regex.match(r"\p{L}[\p{L}\p{M}]*", first)
            if not mt or not 2 <= len(mt.group(0)) <= 12:
                return None
            w = mt.group(0)
            return (self.template(lang, IDS[typ], N=n, M=m, W=w),
                    {"num_paragraphs": n, "nth_paragraph": m, "first_word": w}, c)
        if typ == "no_comma":
            if any(x in c for x in COMMAS):
                return None
            return self.template(lang, IDS[typ]), {}, c
        if typ == "words":
            n = instructions_util.count_words(c)
            if rng.random() < 0.5:
                rel, f = "less than", (n + rng.randint(10, 40)) // 10 * 10 + 10
            else:
                rel, f = "at least", max(20, (n - rng.randint(0, 20)) // 10 * 10)
            return self.template(lang, f"length_constraints:number_words:{rel}", N=f), {"num_words": f, "relation": rel}, c
        if typ == "sentences":
            n = instructions_util.count_sentences(c)
            if rng.random() < 0.5:
                rel, f = "less than", n + rng.randint(1, 3)
            else:
                rel, f = "at least", max(2, n - rng.randint(0, 2))
            return (self.template(lang, f"length_constraints:number_sentences:{rel}", N=f),
                    {"num_sentences": f, "relation": rel}, c)
        if typ == "quotation":
            s = c.strip()
            if s.startswith('"'):
                return None
            return self.template(lang, IDS[typ]), {}, f'"{s}"'
        raise ValueError(typ)

    def retrofit(self, r, typ):
        iid = IDS[typ]
        ids = r["instruction_id_list"]
        if iid in ids or any(iid in CONFLICTS.get(x, ()) or x in CONFLICTS.get(iid, ()) for x in ids):
            return None
        got = self.make(r, typ)
        if not got or not got[0]:
            return None
        text, kw, comp = got
        sep = "\n\n" if "\n" in r["prompt"] else " "
        before = typ != "repeat" and self.rng.random() < 0.25  # repeat wording refers to the request above
        prompt = f"{text}{sep}{r['prompt']}" if before else f"{r['prompt']}{sep}{text}"
        new_ids, new_kw = ids + [iid], r["kwargs"] + [kw]
        ok, _ = verify(f"v5-{r['lang']}-{r['row_id']}", prompt, comp, new_ids, new_kw)
        if not ok:
            return None
        return dict(r, row_id=f"{r['row_id']}-v5", prompt=prompt, completion=comp, instruction_id_list=new_ids,
                    kwargs=new_kw, source="v5-retrofit", v5_type=typ)


def main():
    n_extra = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    rng = random.Random("v5-retrofit-20261208")
    rows = [json.loads(l) for l in open(T / "pooled-v4.jsonl")]
    templates = json.loads((ROOT / "data" / "v5" / "templates.json").read_text())
    samples = {}
    for f in ("samples.jsonl", "samples_v3hard.jsonl"):
        for l in open(ROOT / "data" / "distill" / f):
            d = json.loads(l)
            samples.setdefault(d["prompt"], []).extend(s["text"] for s in d["samples"])
    b = Builder(rows, templates, samples, rng)
    order = rows[:]
    rng.shuffle(order)
    used, extra, tried = set(), [], collections.Counter()
    key = lambda r: r["row_id"] + r["lang"] + r["arm"]  # noqa: E731
    # repeat_prompt first: only rows whose other constraints still hold once the request is copied
    # into the answer qualify (about 3%), so each such row is used twice (new template draw + placement).
    rep_quota = round(n_extra * WEIGHTS["repeat"] / sum(WEIGHTS.values()))
    reps = collections.Counter()
    for r in order + order:
        if len(extra) >= rep_quota:
            break
        if reps[key(r)] >= 2 or (reps[key(r)] == 0 and key(r) in used):
            continue
        tried["repeat"] += 1
        x = b.retrofit(r, "repeat")
        if x:
            x["row_id"] += f"-{reps[key(r)]}"
            reps[key(r)] += 1
            used.add(key(r))
            extra.append(x)
    print(f"repeat: {len(extra)}/{rep_quota} (tried {tried['repeat']})", flush=True)
    rest = {t: w for t, w in WEIGHTS.items() if t != "repeat"}
    quota = {t: round((n_extra - len(extra)) * w / sum(rest.values())) for t, w in rest.items()}
    for typ in quota:
        got = 0
        for r in order:
            if got >= quota[typ]:
                break
            if key(r) in used:
                continue
            tried[typ] += 1
            x = b.retrofit(r, typ)
            if x:
                used.add(key(r))
                extra.append(x)
                got += 1
        print(f"{typ}: {got}/{quota[typ]} (tried {tried[typ]})", flush=True)
    seen = {r["prompt"] for r in rows}
    extra = [x for x in extra if x["prompt"] not in seen]
    with open(T / "v5-extra.jsonl", "w") as f:
        for x in extra:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    allr = rows + extra
    rng.shuffle(allr)
    with open(T / "pooled-v5.jsonl", "w") as f:
        for x in allr:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(T / "pooled-v5.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows([[x["prompt"], x["completion"]] for x in allr])
    print(f"extra {len(extra)} rows from {len(rows)}; pooled-v5 {len(allr)}")
    print("by type", dict(collections.Counter(x["v5_type"] for x in extra)))
    print("by lang", dict(collections.Counter(x["lang"] for x in extra)))


if __name__ == "__main__":
    main()
