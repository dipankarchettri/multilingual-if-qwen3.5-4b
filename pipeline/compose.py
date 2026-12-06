"""Attach 1 to 3 verifiable constraints to each plain English task (invent output).

Two row kinds:
  native  constraints that survive translation (counts, symbols, layout). After Localize/Translate the
          prompt and completion are both in the target language.
  cross   prompt will be in the target language but the answer must stay English ("answer in English,
          all lowercase"). Marco has about 87 such prompts per language file. Adds change_case and
          English-text constraints; the verified English completion is restored after translation.

Constraint text comes from the checkers' own build_description, so wording matches what is scored.

  .venv-tools/bin/python pipeline/compose.py data/pipeline/pilot_seeds.jsonl data/pipeline/pilot_composed.jsonl
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ifcheck import describe, instructions_registry  # noqa: E402

CONFLICTS = instructions_registry.INSTRUCTION_CONFLICTS


def native_pool(rng):
    """(id, kwargs) samplers for constraints whose parameters survive translation."""
    return {
        "punctuation:no_comma": lambda: {},
        "length_constraints:number_sentences": lambda: rng.choice(
            [{"relation": "less than", "num_sentences": rng.randint(4, 10)},
             {"relation": "at least", "num_sentences": rng.randint(3, 8)}]),
        "length_constraints:number_words": lambda: rng.choice(
            [{"relation": "less than", "num_words": rng.choice([80, 100, 150, 200])},
             {"relation": "at least", "num_words": rng.choice([50, 80, 120, 150])}]),
        "length_constraints:number_paragraphs": lambda: {"num_paragraphs": rng.randint(2, 4)},
        "detectable_format:number_bullet_lists": lambda: {"num_bullets": rng.randint(2, 5)},
        "detectable_format:title": lambda: {},
        "detectable_format:number_highlighted_sections": lambda: {"num_highlights": rng.randint(1, 3)},
        "detectable_content:number_placeholders": lambda: {"num_placeholders": rng.randint(1, 3)},
        "detectable_content:postscript": lambda: {"postscript_marker": "P.S."},
        "startend:quotation": lambda: {},
        "combination:two_responses": lambda: {},
        "detectable_format:json_format": lambda: {},
    }


def cross_pool(rng):
    pool = native_pool(rng)
    pool.update({
        "change_case:english_lowercase": lambda: {},
        "change_case:english_capital": lambda: {},
        "change_case:capital_word_frequency": lambda: {"capital_relation": rng.choice(["less than", "at least"]),
                                                      "capital_frequency": rng.randint(2, 10)},
        "startend:end_checker": lambda: {"end_phrase": rng.choice(["Any other questions?",
                                                                    "Is there anything else I can help with?"])},
        "detectable_format:multiple_sections": lambda: {"section_spliter": rng.choice(["Section", "SECTION"]),
                                                        "num_sections": rng.randint(2, 4)},
    })
    return pool


def pick(rng, pool, k, fixed=()):
    chosen = list(fixed)
    ids = [i for i in pool if i not in chosen]
    rng.shuffle(ids)
    for iid in ids:
        if len(chosen) >= k:
            break
        if any(iid in CONFLICTS.get(c, ()) or c in CONFLICTS.get(iid, ()) for c in chosen):
            continue
        chosen.append(iid)
    return chosen


def compose(task, rng, kind):
    pool = native_pool(rng) if kind == "native" else cross_pool(rng)
    k = rng.choices([1, 2, 3], weights=[3, 4, 3])[0]
    fixed = ()
    if kind == "cross":  # Marco pairs case rules with "answer in English"; conflict table forbids it, Marco does it
        fixed = (rng.choice(["change_case:english_lowercase", "change_case:english_capital",
                             "change_case:capital_word_frequency"]),)
        k = max(k, 1)
    ids = pick(rng, pool, k, fixed)
    kwargs = [pool[i]() for i in ids]
    text = " ".join(describe(i, kw) for i, kw in zip(ids, kwargs))
    if kind == "cross":  # checked, but not restated: the case rule already says "in English" (as in Marco)
        ids.append("language:response_language")
        kwargs.append({"language": "en"})
    return ids, kwargs, f"{task.strip()} {text}"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cross_share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    prefix = sys.argv[4] if len(sys.argv) > 4 else "r"  # distinct per batch so row ids never collide
    rng = random.Random(f"20261205-{prefix}")
    rows, seen = [], set()
    for n, line in enumerate(open(src)):
        r = json.loads(line)
        task = (r.get("enhanced_prompt") or r.get("original_prompt") or r.get("prompt") or "").strip()
        if not task or task in seen:
            continue
        seen.add(task)
        kind = "cross" if rng.random() < cross_share else "native"
        ids, kwargs, prompt = compose(task, rng, kind)
        rows.append({"row_id": f"{prefix}{n:05d}", "kind": kind, "task": task, "prompt": prompt,
                     "instruction_id_list": ids, "kwargs": kwargs})
    prompts = [r["prompt"] for r in rows]
    assert len(prompts) == len(set(prompts)), "composed prompts must be unique (joins use exact prompt text)"
    with open(dst, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows -> {dst} ({sum(r['kind'] == 'cross' for r in rows)} cross)")


if __name__ == "__main__":
    main()
