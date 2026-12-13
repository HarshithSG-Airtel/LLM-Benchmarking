"""Generate teacher records (tap-compatible JSONL) from a prompt set, using the live vLLM.

Each record stores the exact prompt token ids, the sampled token ids and the teacher's top-k
logprobs (as token ids), so training needs no re-tokenization at all.

  python -m kd.gen_teacher_data --n 5000 --out /mnt/tmp/qwen_mind/kd_data/teacher.jsonl

Prompts default to Magicoder OSS-Instruct (coding instructions). Prompts that share any
13-word span with a LiveCodeBench problem are dropped (benchmark contamination guard).
Resumable: prompts already in --out are skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]


def shingles(text: str, n: int = 13) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def eval_shingles() -> set[str]:
    sys.path.insert(0, str(REPO))
    try:
        from llmbench import fetch
        out: set[str] = set()
        for f in fetch.HF_FILES["livecodebench"][1]:
            p = fetch.path("livecodebench", f)
            if p.exists():
                for line in open(p):
                    out |= shingles(json.loads(line)["question_content"])
        return out
    except Exception as e:
        print(f"[warn] no contamination guard: {e}")
        return set()


def load_prompts(src: str, field: str, n: int) -> list[str]:
    if src.endswith(".jsonl"):
        return [json.loads(l)[field] for l in open(src)][:n]
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files
    cache = os.environ.get("QWENMIND_CACHE", "/mnt/tmp/qwen_mind/hf")
    files = [f for f in list_repo_files(src, repo_type="dataset") if f.endswith((".parquet", ".jsonl"))]
    out: list[str] = []
    for f in files:
        p = hf_hub_download(src, f, repo_type="dataset", cache_dir=cache)
        df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_json(p, lines=True)
        out += df[field].astype(str).tolist()
        if len(out) >= n * 2:
            break
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="ise-uiuc/Magicoder-OSS-Instruct-75K")
    ap.add_argument("--field", default="problem")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="/mnt/tmp/qwen_mind/kd_data/teacher.jsonl")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="nvidia/Qwen3.8-27B-NVFP4")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--thinking", action="store_true", help="enable thinking (long traces)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["prompt_idx"] for l in open(out) if l.strip()}
    guard = eval_shingles()
    prompts = load_prompts(a.prompts, a.field, a.n)
    todo = []
    dropped = 0
    for i, p in enumerate(prompts):
        if len(todo) + len(done) >= a.n:
            break
        if i in done:
            continue
        if guard and shingles(p) & guard:
            dropped += 1
            continue
        todo.append((i, p))
    print(f"{len(done)} done, {len(todo)} to generate, {dropped} dropped by contamination guard", flush=True)

    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    async with httpx.AsyncClient(base_url=a.base_url, timeout=3600) as http:
        async def one(i: int, prompt: str):
            msgs = [{"role": "user", "content": prompt}]
            body = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens, "temperature": a.temperature,
                    "logprobs": True, "top_logprobs": a.top_k, "return_tokens_as_token_ids": True,
                    "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": a.thinking}}
            async with sem:
                r = await http.post("/chat/completions", json=body)
            if r.status_code != 200:
                print(f"  [{i}] HTTP {r.status_code}: {r.text[:200]}", flush=True)
                return
            d = r.json()
            ch = d["choices"][0]
            toks = [{"t": t["token"], "lp": t["logprob"],
                     "k": [[x["token"], x["logprob"]] for x in t.get("top_logprobs") or []]}
                    for t in (ch.get("logprobs") or {}).get("content") or []]
            rec = {"prompt_idx": i, "source": a.prompts,
                   "request": {"messages": msgs, "params": {k: body[k] for k in ("temperature", "max_tokens", "chat_template_kwargs")}},
                   "response": {"text": ch["message"].get("content"), "finish_reason": ch.get("finish_reason"),
                                "tokens": toks, "prompt_token_ids": d.get("prompt_token_ids"),
                                "usage": d.get("usage")}}
            async with lock:
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

        tasks = [one(i, p) for i, p in todo]
        for k in range(0, len(tasks), 200):
            await asyncio.gather(*tasks[k:k + 200])
            print(f"  {min(k + 200, len(tasks))}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
