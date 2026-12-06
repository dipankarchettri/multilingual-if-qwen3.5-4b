"""Re-attach constraints to localized/translated rows and keep only rows that still pass.

Join: translation_join_id -> the row's English original (target_language == "original") -> exact English
prompt -> composed constraints. Native rows keep the translated completion; cross rows ("answer in English")
get the verified English completion back. Every row is re-checked with the benchmark checker, plus:
  - native rows: the completion must be in the target language (langdetect where it knows the language,
    else a script check), since a translated answer that stayed English teaches the wrong thing
  - cross rows: the translated prompt must not still be English
  - length cap

  .venv-tools/bin/python pipeline/verify_translated.py localize data/pipeline/pilot_verified.jsonl \
      data/pipeline/pilot_localize.jsonl data/pipeline/pilot_localize_verified.jsonl
"""
import collections
import json
import re
import sys
from pathlib import Path

import langdetect

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ifcheck import LANGDETECT, verify  # noqa: E402

MAX_CHARS = 5000
SCRIPT = {  # languages langdetect cannot identify
    "kk": re.compile(r"[Ѐ-ӿ]"),
    "yo": re.compile(r"[ẹọṣẸỌṢàáèéìíòóùúÀÁÈÉÌÍÒÓÙÚ]"),
    "ms": re.compile(r"[A-Za-z]"),
}


def lang_of(code):
    """'sw-Latn-KE' -> 'sw'; 'zh-Hans-CN' -> 'zh'."""
    return code.split("-")[0].lower()


def in_language(text, lang):
    if lang in SCRIPT:
        letters = [ch for ch in text if ch.isalpha()]
        if not letters:
            return False
        if lang == "kk":
            return sum(bool(SCRIPT["kk"].match(ch)) for ch in letters) / len(letters) > 0.8
        if lang == "yo":  # Latin script; Yoruba diacritics must be present and the text must not be English
            return bool(SCRIPT["yo"].search(text)) and _detect(text) != "en"
        return _detect(text) not in ("en",)
    code = {"zh": "zh-cn"}.get(lang, lang)
    return code in LANGDETECT and _detect(text) == code


def _detect(text):
    try:
        return langdetect.detect(text)
    except langdetect.LangDetectException:
        return None


def main():
    arm, verified_path, gen_path, out_path = sys.argv[1:5]
    english = {r["prompt"]: r for r in map(json.loads, open(verified_path))}
    gen = [json.loads(l) for l in open(gen_path)]
    originals = {g["translation_join_id"]: g for g in gen if g.get("target_language_code") == "original"}
    stats = collections.Counter()
    per_lang = collections.defaultdict(collections.Counter)
    out = []
    for g in gen:
        if g.get("target_language_code") == "original":
            continue
        lang = lang_of(g["target_language_code"])
        o = originals.get(g.get("translation_join_id"))
        row = english.get((o or {}).get("original_prompt") or (o or {}).get("prompt"))
        if row is None:
            stats["unjoined"] += 1
            continue
        prompt = (g.get("enhanced_prompt") or g.get("original_prompt") or "").strip()
        if row["kind"] == "cross":
            completion = row["completion"]
            lang_ok = _detect(prompt) != "en"
        else:
            completion = (g.get("enhanced_completion") or g.get("original_completion") or "").strip()
            lang_ok = in_language(completion, lang)
        c = per_lang[lang]
        c["total"] += 1
        if not prompt or not completion:
            c["empty"] += 1
            continue
        if len(completion) > MAX_CHARS:
            c["too_long"] += 1
            continue
        if not lang_ok:
            c["wrong_language"] += 1
            continue
        ok, _ = verify(f"{row['row_id']}-{lang}", prompt, completion, row["instruction_id_list"], row["kwargs"])
        if not ok:
            c["failed_constraints"] += 1
            continue
        c["kept"] += 1
        out.append({"row_id": row["row_id"], "lang": lang, "arm": arm, "kind": row["kind"], "prompt": prompt,
                    "completion": completion, "instruction_id_list": row["instruction_id_list"],
                    "kwargs": row["kwargs"]})
    with open(out_path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"unjoined": stats["unjoined"], **{k: dict(v) for k, v in sorted(per_lang.items())}}, indent=1))
    print(f"kept {len(out)} -> {out_path}")


if __name__ == "__main__":
    main()
