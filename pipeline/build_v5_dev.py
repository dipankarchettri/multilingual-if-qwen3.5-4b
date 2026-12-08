"""Dev check for v5: add one new-type or reworded constraint to each private dev prompt, worded with the
HELD-OUT dev templates (never used in training), so the score measures transfer to unseen wording.

Parameters come from the prompt and from the base model's dev answer (results/dev/base), not from any
tuned model: keywords are topical prompt words, forbidden words are words the base answer used, letter and
length thresholds are set where the base answer would need to change.

  .venv-tools/bin/python pipeline/build_v5_dev.py      -> data/dev5/marco_fmt/<lang>.jsonl
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v5 import CONFLICTS, IDS, LATIN, safe, words  # noqa: E402
import instructions_util  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "dev5" / "marco_fmt"
TYPES = ["repeat", "kwexist", "kwfreq", "forbidden", "letter", "nth", "no_comma", "words", "sentences", "quotation"]
LATIN_DEV = LATIN | {"de", "cs", "hu", "vi"}


def main():
    rng = random.Random("v5-dev-20261208")
    tpl = json.loads((ROOT / "data" / "v5" / "templates.json").read_text())
    base = {}
    for f in (ROOT / "results" / "dev" / "base").glob("*.jsonl"):
        for l in open(f):
            d = json.loads(l)
            base[d["prompt"]] = d["response"]
    rows = [json.loads(l) for l in open(ROOT / "data" / "dev" / "dev.jsonl")]
    by, cnt = collections.defaultdict(list), collections.Counter()
    for i, r in enumerate(rows):
        lang, p, a = r["lang"], r["prompt"], base.get(r["prompt"], "")
        alang = "en" if r["kind"] == "cross" else lang
        types = TYPES[:]
        rng.shuffle(types)
        for typ in types:
            iid = IDS[typ]
            if iid in r["instruction_id_list"] or typ != "repeat" and any(iid in CONFLICTS.get(x, ()) or x in CONFLICTS.get(iid, ())
                                                      for x in r["instruction_id_list"]):
                continue
            key = iid
            vals, kw = {}, {}
            pw = [w for w in words(p, lang) if safe(w)]
            if typ == "repeat":
                kw = {"prompt_to_repeat": p}
            elif typ in ("kwexist", "kwfreq", "nth"):
                if not pw:
                    continue
                w = rng.choice(pw)
                if typ == "kwexist":
                    kw, vals = {"keywords": [w]}, {"W": w}
                elif typ == "kwfreq":
                    rel, f = rng.choice([("at least", rng.choice([2, 3])), ("less than", rng.choice([2, 3]))])
                    key, kw, vals = f"{iid}:{rel}", {"keyword": w, "frequency": f, "relation": rel}, {"W": w, "N": f}
                else:
                    n = rng.choice([3, 4])
                    m = rng.randint(1, n)
                    kw, vals = {"num_paragraphs": n, "nth_paragraph": m, "first_word": w}, {"N": n, "M": m, "W": w}
            elif typ == "forbidden":
                used = [w for w in words(a, alang) if safe(w) and w.lower() in p.lower()]
                if not used:
                    continue
                w = rng.choice(used)
                kw, vals = {"forbidden_words": [w]}, {"W": w}
            elif typ == "letter":
                low = a.lower()
                c = {ch: low.count(ch) for ch in "abcdefghijklmnopqrstuvwxyz"}
                if alang in LATIN_DEV and rng.random() < 0.5:
                    ch = rng.choice([k for k, v in c.items() if 3 <= v <= 40] or ["e"])
                    rel, f = "at least", max(3, c[ch] + rng.randint(1, 5))
                else:
                    ch = rng.choice([k for k, v in c.items() if 1 <= v <= 20] or ["n"])
                    rel, f = "less than", max(1, c[ch] - rng.randint(0, 3))
                key, kw, vals = f"{iid}:{rel}", {"letter": ch, "let_frequency": f, "let_relation": rel}, {"L": ch, "N": f}
            elif typ == "words":
                n = instructions_util.count_words(a) if a else 150
                rel = rng.choice(["less than", "at least"])
                f = max(20, int(n * 0.7) // 10 * 10) if rel == "less than" else (int(n * 1.3) // 10 + 1) * 10
                key, kw, vals = f"length_constraints:number_words:{rel}", {"num_words": f, "relation": rel}, {"N": f}
            elif typ == "sentences":
                n = instructions_util.count_sentences(a) if a else 8
                rel = rng.choice(["less than", "at least"])
                f = max(2, int(n * 0.7)) if rel == "less than" else int(n * 1.3) + 1
                key = f"length_constraints:number_sentences:{rel}"
                kw, vals = {"num_sentences": f, "relation": rel}, {"N": f}
            opts = [t for t in tpl.get(lang, {}).get(key, {}).get("dev", []) if t]
            if not opts:
                continue
            text = opts[0]
            for k, v in vals.items():
                text = text.replace("{" + k + "}", str(v))
            prompt = f"{p}\n\n{text}" if "\n" in p else f"{p} {text}"
            by[lang].append({"key": i, "prompt": prompt, "instruction_id_list": r["instruction_id_list"] + [iid],
                             "kwargs": r["kwargs"] + [kw], "v5_type": typ})
            cnt[typ] += 1
            break
    OUT.mkdir(parents=True, exist_ok=True)
    for lang, rs in by.items():
        with open(OUT / f"{lang}.jsonl", "w") as f:
            for x in rs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in sorted(by.items())}, dict(cnt))


if __name__ == "__main__":
    main()
