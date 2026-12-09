"""v3 step 1 (GPU, .venv-vllm): sample N answers from the BASE model for every unique training prompt.

Same engine settings as the Marco eval (language_model_only, enable_thinking False, pinned revision), sampled at
Qwen's recommended non-thinking settings so the N answers differ. Output: data/distill/samples.jsonl.

  .venv-vllm/bin/python pipeline/distill_generate.py --n 4 --gpu-mem 0.35
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.35)
    ap.add_argument("--chunk", type=int, default=1000, help="prompts per generate call (saved after each)")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (smoke test)")
    ap.add_argument("--out", default=str(ROOT / "data" / "distill" / "samples.jsonl"))
    ap.add_argument("--prompts", default=None, help="jsonl with a 'prompt' field: sample only these prompts")
    ap.add_argument("--lora", default=None, help="LoRA adapter dir to sample from (e.g. the v3 model)")
    ap.add_argument("--own-prompts", action="store_true", help="sample exactly the --prompts file (new prompts)")
    a = ap.parse_args()
    prompts = []
    for arm in ("localize", "translate"):
        for r in map(json.loads, open(ROOT / "data" / "train" / f"{arm}.jsonl")):
            prompts.append(r["prompt"])
    prompts = list(dict.fromkeys(prompts))  # English rows are shared by both arms
    if a.prompts and a.own_prompts:
        prompts = list(dict.fromkeys(json.loads(l)["prompt"] for l in open(a.prompts)))
    elif a.prompts:
        keep = {json.loads(l)["prompt"] for l in open(a.prompts)}
        prompts = [p for p in prompts if p in keep]
    if a.limit:
        prompts = prompts[: a.limit]
    done = set()
    if Path(a.out).exists():  # resume: skip prompts already written
        done = {json.loads(l)["prompt"] for l in open(a.out)}
    todo = [p for p in prompts if p not in done]
    print(f"{len(prompts)} unique prompts x {a.n} samples; {len(done)} already done, {len(todo)} to go")
    if not todo:
        return
    from vllm import LLM, SamplingParams
    extra, lora = {}, None
    if a.lora:
        import os
        from vllm.lora.request import LoRARequest
        extra = dict(enable_lora=True, max_lora_rank=16)
        lora = LoRARequest("sampler", 1, os.path.abspath(a.lora))
    llm = LLM(model=MODEL, revision=REVISION, dtype="bfloat16", seed=0, gpu_memory_utilization=a.gpu_mem,
              max_model_len=8192, language_model_only=True, **extra)
    params = SamplingParams(n=a.n, temperature=0.7, top_p=0.8, top_k=20, max_tokens=a.max_tokens, seed=0)
    for i in range(0, len(todo), a.chunk):  # chunks are appended, so a killed run resumes where it stopped
        part = todo[i:i + a.chunk]
        outs = llm.chat([[{"role": "user", "content": p}] for p in part], params, lora_request=lora,
                        chat_template_kwargs={"enable_thinking": False})
        with open(a.out, "a") as f:
            for p, o in zip(part, outs):
                f.write(json.dumps({"prompt": p, "samples": [{"text": c.text, "finish_reason": c.finish_reason}
                                                             for c in o.outputs]}, ensure_ascii=False) + "\n")
        print(f"done {min(i + a.chunk, len(todo))}/{len(todo)} new prompts", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
