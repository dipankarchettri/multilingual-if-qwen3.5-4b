"""Stage and upload the Hugging Face release: the released adapter (v7) (model repo) and the training data (dataset repo).

  .venv-vllm/bin/python release/build_hf.py stage            -> release/out/{model,dataset}
  .venv-vllm/bin/python release/build_hf.py upload [--public] -> private repos unless --public
"""
import ast
import collections
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release" / "out"
MODEL, DATASET = "dadodido/Qwen3.5-4B-MIF-LoRA", "dadodido/mif-verified-multilingual"
RESPONSES = "dadodido/mif-marco-responses"
RUNS = {"base": "qwen35-4b-base-g035", "pooled-v4": "qwen35-4b-mif-pooled-v4", "pooled-v6": "qwen35-4b-mif-pooled-v6",
        "dpo-v7": "qwen35-4b-mif-dpo-v7"}
REL, REL_RUN, REL_CMP = "dpo-v7", "qwen35-4b-mif-dpo-v7", "compare-v7.md"  # released adapter and its Marco comparison
GITHUB, GITHUB_URL = "dipankarchettri/multilingual-if-qwen3.5-4b", "https://github.com/dipankarchettri/multilingual-if-qwen3.5-4b"
ADAPTER = ROOT / "models" / REL_RUN
KEEP = ["adapter_model.safetensors", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "trainer_state.json"]
TRAINED = {"sw", "yo_local", "kk", "bn", "ur", "ko", "ja", "pl", "tr", "el", "uk", "ar_local"}


def summ(run):
    return json.loads((ROOT / "results" / run / "summary.json").read_text())


def fill(text, **kv):
    for k, v in kv.items():
        text = text.replace("{" + k + "}", str(v))
    left = re.findall(r"\{[A-Z_]+\}", text)
    assert not left, left
    return text


def model_card():
    """All Marco numbers come from results/<REL_CMP> (eval/compare.py, the same scoring as the README)."""
    md = (ROOT / "results" / REL_CMP).read_text().splitlines()
    per = {}
    for l in md:
        c = [x.strip() for x in l.strip("|").split("|")]
        if len(c) > 6 and c[0] not in ("file", "---"):
            per[c[0]] = (float(c[2]), float(c[5]))  # base, released (last column pair)
    def agg(tag):
        l = next(x for x in md if x.startswith(f"**{tag}**") and f"{REL} " in x)
        base = float(l.split("base ")[1].split(";")[0])
        v6 = l.split(f"{REL} ")[1]
        return base, float(v6.split(" ")[0]), v6.split("delta ")[1].split(",")[0], v6.split("95% CI ")[1].split(")")[0]
    a, t, h = agg("all primary"), agg("trained langs"), agg("held-out langs")
    b, v = summ("qwen35-4b-base-g035"), summ(REL_RUN)
    be, ve = b["per_file"]["en"]["prompt_strict"], v["per_file"]["en"]["prompt_strict"]
    rows = ["| Language file | Trained | Base | Adapter | Change |", "|---|---|---|---|---|"]
    for f, (x, y) in sorted(per.items(), key=lambda kv: kv[1][1] - kv[1][0], reverse=True):
        rows.append(f"| {f} | {'yes' if f in TRAINED else 'no'} | {x:.3f} | {y:.3f} | {y - x:+.3f} |")
    vals = dict(B_ALL=f"{a[0]:.3f}", V_ALL=f"{a[1]:.3f}", D_ALL=f"{float(a[2]):+.3f}", CI_ALL=a[3],
                B_TR=f"{t[0]:.3f}", V_TR=f"{t[1]:.3f}", D_TR=f"{float(t[2]):+.3f}",
                B_HO=f"{h[0]:.3f}", V_HO=f"{h[1]:.3f}", D_HO=f"{float(h[2]):+.3f}",
                B_EN=f"{be:.3f}", V_EN=f"{ve:.3f}", D_EN=f"{ve - be:+.3f}", PER_LANG="\n".join(rows))
    return fill((ROOT / "release" / "model_card.md").read_text(), MODEL=MODEL, DATASET=DATASET, GITHUB=GITHUB,
                GITHUB_URL=GITHUB_URL, **vals)


def clean(r, keep_source):
    ids = r["instruction_id_list"]
    kw = r["kwargs"]
    ids = ids if isinstance(ids, list) else ast.literal_eval(ids)
    kw = kw if isinstance(kw, list) else ast.literal_eval(kw)
    out = {"row_id": r["row_id"], "lang": r["lang"], "arm": r["arm"], "kind": r["kind"], "prompt": r["prompt"],
           "completion": r["completion"], "instruction_id_list": ids, "kwargs": json.dumps(kw, ensure_ascii=False)}
    if keep_source:
        out["source"] = r["source"]
        out["v6_type"] = r.get("v6_type") or ""
        out["short_answer"] = len(r["completion"]) < 200  # Visualize audit: some short answers pass the rules but skip the task
    return out


def stage():
    if OUT.exists():
        shutil.rmtree(OUT)
    m, ds = OUT / "model", OUT / "dataset" / "data"
    m.mkdir(parents=True)
    ds.mkdir(parents=True)
    for f in KEEP:
        shutil.copy(ADAPTER / f, m / f)
    cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
    (m / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (m / "README.md").write_text(model_card())
    n, src = {}, collections.Counter()
    with open(ds / "dpo.jsonl", "w") as f:  # stage 2 (v7) preference pairs
        for l in open(ROOT / "data" / "train" / "dpo-v7.jsonl"):
            x = json.loads(l)
            f.write(json.dumps({k: x[k] for k in ("lang", "source", "rejected_reason", "prompt", "chosen", "rejected")},
                               ensure_ascii=False) + "\n")
    n_dpo = sum(1 for _ in open(ds / "dpo.jsonl"))
    for name, path, keep in (("train", "pooled-v6", True), ("localize", "localize", False), ("translate", "translate", False)):
        rows = [clean(json.loads(l), keep) for l in open(ROOT / "data" / "train" / f"{path}.jsonl")]
        n[name] = len(rows)
        if keep:
            src = collections.Counter(r["source"] for r in rows)
        with open(ds / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    card = fill((ROOT / "release" / "dataset_card.md").read_text(), MODEL=MODEL, GITHUB=GITHUB, GITHUB_URL=GITHUB_URL,
                N_TRAIN=f"{n['train']:,}", N_LOC=f"{n['localize']:,}", N_TRA=f"{n['translate']:,}",
                S_BASE=f"{src['base']:,}", S_V6=f"{src['v6_v4_sample']:,}", S_V3=f"{src['v3']:,}",
                S_AD=f"{src['adaptive_data']:,}", N_DPO=f"{n_dpo:,}")
    (OUT / "dataset" / "README.md").write_text(card)
    print("staged", n, dict(src))
    r = OUT / "responses"
    for name, run in RUNS.items():
        shutil.copytree(ROOT / "results" / run, r / name, ignore=shutil.ignore_patterns("*.txt", "*.md"))
    (r / "README.md").write_text(fill((ROOT / "release" / "responses_card.md").read_text(), MODEL=MODEL,
                                      DATASET=DATASET, GITHUB=GITHUB, GITHUB_URL=GITHUB_URL))


def upload(public, only=()):
    from huggingface_hub import HfApi
    api = HfApi()
    for repo, kind, folder in ((MODEL, "model", OUT / "model"), (DATASET, "dataset", OUT / "dataset"),
                              (RESPONSES, "dataset", OUT / "responses")):
        if only and repo not in only:
            continue
        api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, commit_message="Release")
        print("uploaded", kind, f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage()
    else:
        upload("--public" in sys.argv, [a for a in sys.argv[2:] if "/" in a])
