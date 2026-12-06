"""Generate Marco-Bench-MIF responses with vLLM.

Runs in any Python env that has vllm (stdlib + vllm + huggingface_hub only).
Writes one <lang>.jsonl per benchmark file plus meta.json with exact settings.

Example:
  python eval/generate.py --model Qwen/Qwen3.5-4B --out results/qwen35-4b-base --no-thinking
  python eval/generate.py --model Qwen/Qwen3.5-4B --lora path/to/adapter --lora-rank 16 --out results/runA --no-thinking
"""
import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None, help="HF commit hash; resolved and recorded if omitted")
    p.add_argument("--lora", default=None, help="local LoRA adapter dir (adapter_config.json inside)")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--data-dir", default=str(ROOT / "data" / "marco"))
    p.add_argument("--out", required=True)
    p.add_argument("--files", default="all", help="comma list of file stems (e.g. sw,yo_local) or 'all'")
    p.add_argument("--limit", type=int, default=0, help="max prompts per file (0 = all)")
    p.add_argument("--max-tokens", type=int, default=3072, help="6144 did not reduce truncation for Qwen3.5-4B (runaway answers)")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.35, help="fraction of GPU memory (GPU is shared)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=False to the chat template")
    p.add_argument("--batch-invariant", action="store_true",
                   help="VLLM_BATCH_INVARIANT=1: same output regardless of batch composition (slower)")
    return p.parse_args()


def resolve_revision(model, revision):
    if revision or os.path.isdir(model):
        return revision
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model, revision=revision).sha
    except Exception as e:  # recorded, not fatal
        return f"unresolved: {e}"


def main():
    a = parse_args()
    if a.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    from vllm import LLM, SamplingParams
    import vllm

    data_dir, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = sorted(f.stem for f in data_dir.glob("*.jsonl"))
    if a.files != "all":
        want = a.files.split(",")
        missing = set(want) - set(stems)
        if missing:
            sys.exit(f"unknown files: {sorted(missing)}")
        stems = want

    rows, skipped = [], {}
    for s in stems:
        items = []
        with open(data_dir / f"{s}.jsonl") as f:
            for line in f:
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:  # zh_local.jsonl has one malformed line upstream
                    skipped[s] = skipped.get(s, 0) + 1
        if a.limit:
            items = items[: a.limit]
        rows += [(s, r) for r in items]

    revision = resolve_revision(a.model, a.revision)
    llm_kwargs = dict(model=a.model, dtype=a.dtype, seed=a.seed, gpu_memory_utilization=a.gpu_mem,
                      max_model_len=a.max_model_len, language_model_only=True)
    if a.batch_invariant:  # batch-invariant mode refuses to start without an explicit supported backend
        llm_kwargs["attention_config"] = {"backend": "FLASH_ATTN"}
    if revision and not revision.startswith("unresolved"):
        llm_kwargs["revision"] = revision
    lora_request = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        llm_kwargs.update(enable_lora=True, max_lora_rank=a.lora_rank)
        lora_request = LoRARequest("adapter", 1, os.path.abspath(a.lora))

    try:
        llm = LLM(**llm_kwargs)
    except (TypeError, ValueError) as e:  # vLLM < 0.17 has no language_model_only (multimodal models
        # profile a dummy image/video otherwise, which fails with transformers 5.x for Qwen3.5)
        print(f"retrying with limit_mm_per_prompt instead of language_model_only: {e}", file=sys.stderr)
        llm_kwargs.pop("language_model_only")
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
        llm = LLM(**llm_kwargs)

    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=a.seed)
    messages = [[{"role": "user", "content": r["prompt"]}] for _, r in rows]
    chat_kwargs = {"enable_thinking": False} if a.no_thinking else None
    outputs = llm.chat(messages, params, lora_request=lora_request, chat_template_kwargs=chat_kwargs)

    by_file = {}
    for (s, r), o in zip(rows, outputs):
        c = o.outputs[0]
        by_file.setdefault(s, []).append({
            "key": r["key"], "prompt": r["prompt"], "response": c.text,
            "finish_reason": c.finish_reason, "num_tokens": len(c.token_ids)})
    for s, recs in by_file.items():
        with open(out / f"{s}.jsonl", "w") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "model": a.model, "revision": revision, "lora": a.lora, "lora_rank": a.lora_rank if a.lora else None,
        "files": stems, "limit": a.limit, "n_prompts": len(rows), "skipped_malformed": skipped,
        "sampling": {"temperature": 0.0, "max_tokens": a.max_tokens, "seed": a.seed},
        "max_model_len": a.max_model_len, "dtype": a.dtype, "language_model_only": llm_kwargs.get("language_model_only", False), "chat_template_kwargs": chat_kwargs, "batch_invariant": a.batch_invariant,
        "vllm": vllm.__version__, "python": platform.python_version(),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    try:
        import torch, transformers
        meta.update(torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(rows)} responses for {len(by_file)} files to {out}")


if __name__ == "__main__":
    main()
