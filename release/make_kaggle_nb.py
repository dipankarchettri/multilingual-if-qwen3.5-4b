"""Write the Kaggle notebook (release/kaggle/mif-qwen35-4b.ipynb) and its kernel-metadata.json.

  .venv-tools/bin/python release/make_kaggle_nb.py
  kaggle kernels push -p release/kaggle
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "kaggle"
GH = "https://github.com/dipankarchettri/multilingual-if-qwen3.5-4b"
MODEL, DATASET, RESP = "dadodido/Qwen3.5-4B-MIF-LoRA", "dadodido/mif-verified-multilingual", "dadodido/mif-marco-responses"

cells = [
    ("md", f"""# Multilingual instruction following for Qwen3.5-4B: reproduce the results

This notebook reproduces the Marco-Bench-MIF numbers for the released LoRA adapter on **CPU only**, by rescoring the published model answers with the benchmark's rule checker. It also explores the training data built with Adaption Adaptive Data.

- Model: [{MODEL}](https://huggingface.co/{MODEL})
- Training data: [{DATASET}](https://huggingface.co/datasets/{DATASET})
- Model answers: [{RESP}](https://huggingface.co/datasets/{RESP})
- Code: [{GH}]({GH})

The last section shows how to run the adapter yourself on a GPU. It is off by default."""),
    ("code", f"""!pip install -q langdetect immutabledict nltk absl-py regex
!git clone -q --depth 1 {GH}.git repo
%cd repo"""),
    ("md", "## 1. Download the published answers (base, v4, v6, v7)"),
    ("code", f"""from huggingface_hub import snapshot_download
snapshot_download("{RESP}", repo_type="dataset", local_dir="results/hub")
!ls results/hub"""),
    ("md", """## 2. Rescore and compare

`eval/compare.py` scores every answer with the vendored Marco/IFEval checker and runs a paired bootstrap over prompts. The metric is prompt-level strict accuracy: all of a prompt's rules must pass. It averages over the 29 non-English files and splits them into the 12 trained and 17 unseen languages. This takes about 2 to 4 minutes."""),
    ("code", """import subprocess
from IPython.display import Markdown, display
out = subprocess.run(["python", "eval/compare.py", "results/hub/base", "results/hub/pooled-v6", "results/hub/dpo-v7"],
                     capture_output=True, text=True, check=True).stdout
display(Markdown(out))"""),
    ("md", """Expected for the released adapter (v7, SFT + DPO): 29 languages 0.6245 to 0.6841 (+0.060, CI about +0.053 to +0.067). Trained languages +0.083, unseen languages +0.043. The largest gains are in Swahili and Yoruba. v6 (SFT only) reaches 0.6462."""),
    ("code", """import json
import pandas as pd
rows = []
for run in ["base", "pooled-v4", "pooled-v6", "dpo-v7"]:
    s = json.load(open(f"results/hub/{run}/summary.json"))
    for f, v in s["per_file"].items():
        if not f.endswith("_mt"):
            rows.append({"run": run, "file": f, "prompt_strict": v["prompt_strict"], "looped": v["looped"]})
per = pd.DataFrame(rows).pivot(index="file", columns="run", values="prompt_strict")
per["v7 - base"] = per["dpo-v7"] - per["base"]
per.sort_values("v7 - base", ascending=False).round(3)"""),
    ("code", """import matplotlib.pyplot as plt
p = per.drop(index="en").sort_values("base")
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(range(len(p)), p["base"], color="#c9d3df", label="Qwen3.5-4B base")
ax.scatter(range(len(p)), p["dpo-v7"], color="#1f6feb", zorder=3, label="+ MIF LoRA (v7)")
ax.set_xticks(range(len(p)), p.index, rotation=60)
ax.set_ylabel("prompt-level strict accuracy")
ax.set_title("Marco-Bench-MIF by language (sorted by base score)")
ax.legend(frameon=False)
plt.tight_layout(); plt.show()"""),
    ("md", """## 3. Which rules improved

The pass rate per rule type over the non-English files. The `letter_frequency` rule is noise for non-Latin scripts, because the checker replaces non a-z letters with random ASCII letters."""),
    ("code", """!python eval/analyze_failures.py results/hub/base > /tmp/base.txt 2>/dev/null
!python eval/analyze_failures.py results/hub/dpo-v7 > /tmp/v7.txt 2>/dev/null
def rates(path):
    r = {}
    for l in open(path):
        c = l.split()
        if len(c) == 5 and ":" in c[0]:
            r[c[0]] = float(c[2])
    return r
b, v = rates("/tmp/base.txt"), rates("/tmp/v7.txt")
pd.DataFrame({"base": b, "v7": v}).assign(change=lambda d: d.v7 - d.base).sort_values("change", ascending=False).round(3)"""),
    ("md", f"""## 4. The training data

[{DATASET}](https://huggingface.co/datasets/{DATASET}) has four configs:
- `default`: the 11,144 rows of stage 1 (SFT);
- `dpo`: the 19,953 preference pairs of stage 2;
- `localize` and `translate`: the paired arms built with Adaptive Data Localize and Translate.

Every answer passes all of its rules under the same checker."""),
    ("code", f"""snapshot_download("{DATASET}", repo_type="dataset", local_dir="hfdata")
train = pd.read_json("hfdata/data/train.jsonl", lines=True)
print(len(train), "rows")
display(train.groupby(["lang", "arm"]).size().unstack(fill_value=0))
display(train.source.value_counts().to_frame("rows"))"""),
    ("code", """fam = train.instruction_id_list.explode().str.split(":").str[0].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fam.sort_values().plot.barh(ax=axes[0], color="#1f6feb", title="Rules per family (all rows)")
train[train.v6_type != ""].v6_type.value_counts().sort_values().plot.barh(
    ax=axes[1], color="#2da44e", title="v6: answers kept by rejection sampling, by new rule type")
plt.tight_layout(); plt.show()"""),
    ("md", "Example rows: a prompt with its rules, and the verified answer."),
    ("code", """from IPython.display import display, Markdown
for t in ["repeat", "forbidden", "kwfreq"]:
    r = train[train.v6_type == t].iloc[0]
    display(Markdown(f"**{r.lang} / {t}** rules: `{r.instruction_id_list}`\\n\\n**Prompt:** {r.prompt}\\n\\n**Answer:** {r.completion[:700]}"))"""),
    ("code", """# Re-check a sample of training rows with the benchmark checker: every row should pass.
import sys, random, contextlib, io
sys.path.insert(0, "eval")
import score
ok, n = 0, 0
for r in train.sample(300, random_state=0).itertuples():
    inp = score.em.InputExample(key=0, instruction_id_list=list(r.instruction_id_list), prompt=r.prompt,
                                kwargs=json.loads(r.kwargs))
    random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        res = score.em.test_instruction_following_strict(inp, {r.prompt: r.completion})
    ok += res.follow_all_instructions; n += 1
print(f"{ok}/{n} sampled training rows pass all their rules")"""),
    ("md", f"""## 5. Run the adapter yourself (GPU, optional)

This needs a GPU with about 16 GB and bf16 support, plus vLLM 0.19.1. It was tested on an RTX 6000 Ada; Kaggle's T4 and P100 have no bf16. Set `RUN_GENERATION = True` to try it."""),
    ("code", f"""RUN_GENERATION = False
if RUN_GENERATION:
    !pip install -q vllm==0.19.1
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    adapter = snapshot_download("{MODEL}")
    llm = LLM(model="Qwen/Qwen3.5-4B", enable_lora=True, max_lora_rank=16, language_model_only=True, max_model_len=8192)
    prompts = ["Andika shairi fupi kuhusu bahari. Usitumie koma yoyote.",
               "Γράψε μια σύντομη περιγραφή της Αθήνας σε ακριβώς 3 παραγράφους, χωρισμένες με ***."]
    msgs = [[{{"role": "user", "content": p}}] for p in prompts]
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    for name, lora in [("base", None), ("MIF LoRA", LoRARequest("mif", 1, adapter))]:
        for p, o in zip(prompts, llm.chat(msgs, sp, lora_request=lora, chat_template_kwargs={{"enable_thinking": False}})):
            print(f"--- {{name}}: {{p}}\\n{{o.outputs[0].text}}\\n")"""),
]


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                          "language_info": {"name": "python"}}, "cells": []}
    for i, (kind, src) in enumerate(cells):
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i:02d}", "metadata": {}, "source": src}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        nb["cells"].append(c)
    D.mkdir(exist_ok=True)
    (D / "mif-qwen35-4b.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = {"id": "dipankarchettri/multilingual-instruction-following-qwen3-5-4b",
            "title": "Multilingual instruction following Qwen3.5-4B",
            "code_file": "mif-qwen35-4b.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": False, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (D / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", D)


if __name__ == "__main__":
    main()
