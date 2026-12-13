"""Structured-intake adapter: a free-text message (Yoruba first; also Swahili, Kazakh, Bengali, English) is turned into
JSON for a schema given in the prompt.

Labels are correct by construction: a structured record is sampled first, Adaptive Data (adapt) writes an English
message stating exactly those facts, Adaptive Data Translate puts it into the target language, and automatic checks
drop rows whose numbers or names did not survive. Four schemas train; `transport_request` is held out for testing.

  .venv-tools/bin/python pipeline/build_intake.py records            -> data/intake/records.jsonl
  (API) pipeline/build_intake.py english [--estimate-only]           -> data/intake/english.jsonl
  (API) pipeline/build_intake.py translate [--estimate-only]         -> data/intake/messages.jsonl
  .venv-tools/bin/python pipeline/build_intake.py build              -> data/train/intake-v1.{jsonl,csv}, data/intake/test_fmt/
  .venv-tools/bin/python pipeline/build_intake.py score <results dir> [more dirs]

Pre-registered (2026-12-14, before any result): models compared on the intake test set are base Qwen3.5-4B, the
released MIF adapter, and the intake adapter. Primary metric: field accuracy (exact match per field, nulls included)
on Yoruba, seen schemas. Also reported: valid-JSON rate, exact-record rate, the held-out schema, each other language.
The intake adapter is released (as a separate adapter; the MIF adapter is unchanged) if its Yoruba field accuracy beats
both other models with a paired-bootstrap 95% CI above 0. Its dev5 instruction-following score vs the MIF adapter is
reported, not gated.
"""
import collections
import csv
import json
import random
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from intake_schemas import REGION, SENDER, facts, label, make_prompt, sample_record, schemas  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "intake"
TRAIN_SCHEMAS = ["farm_report", "clinic_intake", "civic_report", "market_message"]
HELD_OUT = "transport_request"
N_TRAIN = {"yo": 1600, "sw": 480, "kk": 320, "bn": 320, "en": 480}  # records over the 4 training schemas
N_TEST = {"yo": (160, 60), "sw": (40, 15), "kk": (40, 15), "bn": (40, 15), "en": (40, 15)}  # (seen, held-out)
BLUEPRINT = ("You write realistic short messages that ordinary people send by SMS or chat to public services. "
             "Follow the request exactly: include every listed fact and no other facts. Output only the message text.")
RECIPES = {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}
DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 3)


def gen_prompt(schema_name, fs, town_hint):
    return (f"Write a message from {SENDER[schema_name]}{town_hint}.\n"
            f"Facts to include (all of them, and no others):\n- " + "\n- ".join(fs) + "\n"
            "Write 1 to 3 short sentences of plain, everyday English, in the sender's own voice. Write every number "
            "as digits. Work the facts into natural sentences instead of listing them. Do not add names, dates, "
            "places or numbers that are not listed.")


def records():
    rng = random.Random("intake-records-20261214")
    out = []
    for split, plan in (("train", N_TRAIN), ("test", N_TEST)):
        for lang, n in plan.items():
            jobs = ([(s, n // 4) for s in TRAIN_SCHEMAS] if split == "train"
                    else [(s, n[0] // 4) for s in TRAIN_SCHEMAS] + [(HELD_OUT, n[1])])
            for schema_name, k in jobs:
                for _ in range(k):
                    rlang = lang if lang != "en" else rng.choice(["yo", "sw"])
                    region = REGION[rlang]
                    fields = schemas(region)[schema_name]
                    rec = sample_record(schema_name, fields, rng)
                    fs = facts(schema_name, rec, region)
                    out.append({"id": f"{split}-{lang}-{len(out):05d}", "split": split, "lang": lang, "region": rlang,
                                "schema": schema_name, "record": rec, "facts": fs,
                                "gen_prompt": gen_prompt(schema_name, fs, "")})
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "records.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(out), "records", collections.Counter((r["split"], r["lang"]) for r in out))


def norm_digits(text):
    t = text.translate(DIGITS)
    return re.sub(r"(?<=\d)[,.   ](?=\d{3}\b)", "", t)


def numbers_ok(rec, text):
    t = norm_digits(text)
    return all(re.search(rf"(?<!\d){v}(?!\d)", t) for k, v in rec.items()
               if isinstance(v, int) and not isinstance(v, bool))


def english_ok(r, msg):
    rec, region = r["record"], REGION[r["region"]]
    if not msg or len(msg) > 700 or not numbers_ok(rec, msg):
        return False
    low = msg.lower()
    for k in ("location", "market", "origin", "destination"):
        if k in rec:
            if rec[k] is not None and rec[k].lower() not in low:
                return False
    if all(rec.get(k) is None for k in ("location", "market") if k in rec) and r["schema"] != HELD_OUT:
        if any(t.lower() in low for t in region["towns"]):
            return False  # a town appeared although the label says null
    for k in ("crop", "commodity"):
        if rec.get(k) and rec[k].replace("_", " ")[:4] not in low:
            return False
    return True


def adapt_upload(c, rows, name, col_text):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{name}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt", "completion"] if col_text == "pair" else ["prompt"])
            w.writerows([[x, "-"] if col_text == "pair" else [x] for x in rows])
        kw = {"processing_mode": "raw", "column_mapping": {"prompt": "prompt", "completion": "completion"}} \
            if col_text == "pair" else {}
        up = c.datasets.upload_file(p, name=name, **kw)
    c.datasets.wait_for_completion(up.dataset_id, timeout=1800)
    return up.dataset_id


def english(estimate_only):
    from adaption import Adaption
    from api import with_retry
    rows = [json.loads(l) for l in open(D / "records.jsonl")]
    raw = D / "english_raw.jsonl"
    if not raw.exists():
        c = Adaption()
        ds = adapt_upload(c, [r["gen_prompt"] for r in rows], "mif-intake-english-prompts", "single")
        kw = dict(column_mapping={"prompt": "prompt"}, recipe_specification={"recipes": RECIPES},
                  brand_controls={"blueprint": BLUEPRINT}, training_type="instruction_dataset")
        est = with_retry(c.datasets.adapt, ds, estimate=True, **kw)
        print(f"adapt {len(rows)} rows: estimate {est.estimated_credits_consumed} credits, ~{est.estimated_minutes} min",
              flush=True)
        if estimate_only:
            return
        r = with_retry(c.datasets.adapt, ds, job_specification={"idempotency_key": "mif-intake-english-v1"}, **kw)
        print("adapt run", r.run_id, "->", r.dataset_id, flush=True)
        c.datasets.wait_for_completion(r.dataset_id, timeout=6 * 3600)
        c.datasets.download(r.dataset_id, file_format="jsonl").write_to_file(raw)
    gen = {}
    for l in open(raw):
        g = json.loads(l)
        gen[(g.get("prompt") or g.get("original_prompt") or "").strip()] = (g.get("enhanced_completion") or "").strip()
    keep, stat = [], collections.Counter()
    for r in rows:
        msg = gen.get(r["gen_prompt"].strip(), "")
        good = english_ok(r, msg)
        stat[(r["split"], good)] += 1
        if good:
            keep.append(dict(r, message_en=msg))
    with open(D / "english.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("english kept", dict(stat))


def load_translations(lang):
    """Translations from every raw file for this language (first call plus retries), keyed by English source."""
    tr = {}
    for raw in sorted(D.glob(f"translate_{lang}_raw*.jsonl")):
        gen = [json.loads(l) for l in open(raw)]
        orig = {g["translation_join_id"]: (g.get("original_prompt") or g.get("prompt") or "").strip()
                for g in gen if g.get("target_language_code") == "original"}
        for g in gen:
            if g.get("target_language_code", "").split("-")[0].lower() == lang:
                src = orig.get(g.get("translation_join_id"), "")
                txt = (g.get("enhanced_prompt") if g.get("enhanced_prompt") not in (None, "None") else
                       g.get("original_prompt") or "").strip()
                if src and txt:
                    tr.setdefault(src, txt)
    return tr


def translate(estimate_only, retries=2):
    """Translate returned only part of the rows on some calls, so missing rows are re-sent (new key) up to `retries` times."""
    from adaption import Adaption
    from api import with_retry
    rows = [json.loads(l) for l in open(D / "english.jsonl")]
    c, out, stat = None, [], collections.Counter()
    for lang in ("yo", "sw", "kk", "bn"):
        sub = [r for r in rows if r["lang"] == lang]
        for attempt in range(retries + 1):
            raw = D / (f"translate_{lang}_raw.jsonl" if attempt == 0 else f"translate_{lang}_raw_retry{attempt}.jsonl")
            if raw.exists():
                continue
            tr = load_translations(lang)
            todo = [r for r in sub if r["message_en"].strip() not in tr]
            if not todo:
                break
            c = c or Adaption()
            ds = adapt_upload(c, [r["message_en"] for r in todo], f"mif-intake-en-{lang}-{attempt}", "pair")
            call = lambda **k: c.datasets.translate(ds, sample_rate=1.0, languages=[lang], **k)  # noqa: E731
            est = with_retry(call, estimate=True)
            print(f"translate {lang} attempt {attempt}: {len(todo)} rows, estimate {est.estimated_credits_consumed} credits",
                  flush=True)
            if estimate_only:
                break
            key = f"mif-intake-translate-{lang}-v1" + ("" if attempt == 0 else f"-retry{attempt}")
            t = with_retry(call, idempotency_key=key)
            print("translate", lang, "->", t.dataset_id, flush=True)
            c.datasets.wait_for_completion(t.dataset_id, timeout=6 * 3600)
            c.datasets.download(t.dataset_id, file_format="jsonl").write_to_file(raw)
        tr = load_translations(lang)
        stat[(lang, "translated")] = sum(r["message_en"].strip() in tr for r in sub)
        stat[(lang, "rows")] = len(sub)
        for r in sub:
            msg = tr.get(r["message_en"].strip(), "")
            ratio = len(msg) / max(1, len(r["message_en"]))
            # numbers must stay as digits: spelled-out Yoruba numbers were often mistranslated (27 -> 28)
            good = bool(msg) and 0.4 <= ratio <= 3 and numbers_ok(r["record"], msg) and msg != r["message_en"]
            if good and lang in ("yo", "sw"):
                low = msg.lower()
                good = all(r["record"][k].lower() in low for k in ("location", "market", "origin", "destination")
                           if r["record"].get(k))
            stat[(lang, r["split"], good)] += 1
            if good:
                out.append(dict(r, message=msg))
    if estimate_only:
        return
    out += [dict(r, message=r["message_en"]) for r in rows if r["lang"] == "en"]
    with open(D / "messages.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("translated kept", dict(stat), "total", len(out))


def build():
    rows = [json.loads(l) for l in open(D / "messages.jsonl")]
    rng = random.Random("intake-build-20261214")
    train, test = [], collections.defaultdict(list)
    gold = {}
    for i, r in enumerate(rows):
        fields = schemas(REGION[r["region"]])[r["schema"]]
        prompt, names, order = make_prompt(fields, r["message"], rng)
        completion = label(r["record"], names, order)
        if r["split"] == "train":
            train.append({"row_id": r["id"], "lang": r["lang"], "schema": r["schema"], "source": "intake",
                          "prompt": prompt, "completion": completion})
        else:
            test[r["lang"]].append({"key": i, "prompt": prompt, "instruction_id_list": [], "kwargs": []})
            gold[i] = {"id": r["id"], "lang": r["lang"], "schema": r["schema"], "label": json.loads(completion)}
    replay = [json.loads(l) for l in open(ROOT / "data" / "train" / "pooled-v6.jsonl")]
    replay = [x for x in replay if len(x["completion"]) >= 200]  # Visualize audit: skip short rule-gaming answers
    rng.shuffle(replay)
    mix = train + [{"row_id": x["row_id"], "lang": x["lang"], "schema": "mif", "source": "mif-replay",
                    "prompt": x["prompt"], "completion": x["completion"]} for x in replay[:2500]]
    rng.shuffle(mix)
    T = ROOT / "data" / "train"
    with open(T / "intake-v1.jsonl", "w") as f:
        for x in mix:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(T / "intake-v1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "completion"])
        w.writerows([[x["prompt"], x["completion"]] for x in mix])
    tf = D / "test_fmt"
    tf.mkdir(exist_ok=True)
    for lang, xs in test.items():
        with open(tf / f"{lang}.jsonl", "w") as f:
            for x in xs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (D / "test_gold.json").write_text(json.dumps(gold, ensure_ascii=False))
    print("train intake", len(train), collections.Counter(x["lang"] for x in train), "+ replay", len(mix) - len(train))
    print("test", {k: len(v) for k, v in test.items()},
          collections.Counter((g["lang"], g["schema"] == HELD_OUT) for g in gold.values()))


def parse_json(text):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


def score_dir(rdir):
    gold = {int(k): v for k, v in json.loads((D / "test_gold.json").read_text()).items()}
    per = {}
    for f in Path(rdir).glob("*.jsonl"):
        for l in open(f):
            d = json.loads(l)
            g = gold[d["key"]]
            pred = parse_json(d["response"])
            fields = g["label"]
            if pred is None:
                hits = [0] * len(fields)
            else:
                hits = []
                for k, v in fields.items():
                    p = pred.get(k, "__missing__")
                    if isinstance(v, list) and isinstance(p, list):
                        hits.append(int(sorted(map(str, p)) == sorted(map(str, v))))
                    else:
                        hits.append(int(p == v and type(p) is type(v)))
            per[d["key"]] = {"lang": g["lang"], "held_out": g["schema"] == HELD_OUT, "valid": pred is not None,
                             "field_acc": sum(hits) / len(hits), "exact": int(all(hits))}
    return per


def score(dirs):
    runs = {Path(d).name: score_dir(d) for d in dirs}
    keys = sorted(set.intersection(*(set(r) for r in runs.values())))
    lines = ["| run | group | n | valid JSON | field accuracy | exact record |", "|---|---|---|---|---|---|"]
    groups = [("yo", False), ("yo", True)] + [(l, h) for l in ("sw", "kk", "bn", "en") for h in (False, True)]
    for name, per in runs.items():
        for lang, ho in groups:
            ks = [k for k in keys if per[k]["lang"] == lang and per[k]["held_out"] == ho]
            if ks:
                m = lambda key: sum(per[k][key] for k in ks) / len(ks)  # noqa: E731
                lines.append(f"| {name} | {lang} {'held-out schema' if ho else 'seen schemas'} | {len(ks)} | "
                             f"{m('valid'):.3f} | {m('field_acc'):.3f} | {m('exact'):.3f} |")
    print("\n".join(lines))
    names = list(runs)
    ks = [k for k in keys if runs[names[0]][k]["lang"] == "yo" and not runs[names[0]][k]["held_out"]]
    rng = random.Random(0)
    for a in names:
        for b in names:
            if a >= b:
                continue
            d = [runs[b][k]["field_acc"] - runs[a][k]["field_acc"] for k in ks]
            boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            print(f"**yo seen-schema field accuracy, {b} - {a}**: {sum(d) / len(d):+.4f} "
                  f"(95% CI {boots[49]:+.4f} to {boots[1949]:+.4f}, n={len(d)})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "records":
        records()
    elif cmd == "english":
        english("--estimate-only" in sys.argv)
    elif cmd == "translate":
        translate("--estimate-only" in sys.argv)
    elif cmd == "build":
        build()
    elif cmd == "score":
        score(sys.argv[2:])
