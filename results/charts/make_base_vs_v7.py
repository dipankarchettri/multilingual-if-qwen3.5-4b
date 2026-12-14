"""Base vs v7 dumbbell chart per Marco-Bench-MIF language, from results/compare-v7.md.
  python3 results/charts/make_base_vs_v7.py -> results/charts/base-vs-v7.png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"ar_local": "Arabic", "bn": "Bengali", "cs": "Czech", "de": "German", "el": "Greek", "es_local": "Spanish",
         "fr": "French", "he": "Hebrew", "hu": "Hungarian", "id": "Indonesian", "it": "Italian", "ja": "Japanese",
         "kk": "Kazakh", "ko": "Korean", "ms_local": "Malay", "ne": "Nepali", "nl": "Dutch", "pl": "Polish",
         "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sw": "Swahili", "th": "Thai", "tr": "Turkish",
         "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "yo_local": "Yoruba", "zh_local": "Chinese"}
rows = []
for l in (ROOT / "results" / "compare-v7.md").read_text().splitlines():
    c = [x.strip() for x in l.strip("|").split("|")]
    if len(c) > 8 and c[0] in NAMES:  # columns: file, trained, base, v6, d, v7, ...
        rows.append((NAMES[c[0]], c[1] == "yes", float(c[2]), float(c[5])))
assert len(rows) == 29, len(rows)
rows.sort(key=lambda r: r[2], reverse=True)  # highest base first = bottom row, so the weakest languages sit at the top

INK, INK2, GRID, BASE, V7 = "#191919", "#666666", "#e6e6e6", "#84b9f3", "#1757ac"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(8, 10), dpi=150)
fig.patch.set_facecolor("white")
ys = range(len(rows))
for y, (name, trained, b, v) in zip(ys, rows):
    ax.plot([b, v], [y, y], color=V7 if v >= b else "#dc3c3d", lw=2, alpha=.45, solid_capstyle="round", zorder=1)
    ax.scatter([b], [y], s=70, color=BASE, edgecolor="white", linewidth=2, zorder=2)
    ax.scatter([v], [y], s=70, color=V7, edgecolor="white", linewidth=2, zorder=3)
    if name in ("Swahili", "Yoruba", "Kazakh"):
        ax.text(v + .012, y, f"+{v - b:.3f}", va="center", fontsize=10, color=INK, fontweight="bold")
ax.set_yticks(list(ys), [f"{n} *" if t else n for n, t, _, _ in rows], color=INK)
ax.set_xlim(.2, .9)
ax.set_xlabel("Prompts where every instruction is followed (prompt-level strict)", color=INK2)
ax.grid(axis="x", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, length=0)
ax.scatter([], [], s=70, color=BASE, label="Qwen3.5-4B base"); ax.scatter([], [], s=70, color=V7, label="+ MIF LoRA (v7)")
ax.legend(loc="upper right", frameon=False, fontsize=10.5, labelcolor=INK)
fig.suptitle("Marco-Bench-MIF: base vs fine-tuned, by language", x=.03, ha="left", y=.985, fontsize=15, fontweight="bold", color=INK)
fig.text(.03, .945, "Average of 29 languages: 0.625 to 0.684 (+0.060, 95% CI +0.053 to +0.067).\n"
         "28 of 29 improve (Vietnamese -0.002); largest gains where the base model is weakest.\n"
         "* = language in the training data; the other 17 were never seen in training.",
         ha="left", va="top", fontsize=10, color=INK2)
fig.text(.03, .012, "541 prompts per language, greedy decoding, identical settings. github.com/dipankarchettri/multilingual-if-qwen3.5-4b",
         ha="left", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, .025, 1, .915))
fig.savefig(ROOT / "results" / "charts" / "base-vs-v7.png", facecolor="white")
print("ok")
