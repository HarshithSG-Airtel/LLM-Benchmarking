"""Distill teacher records into a pretrained same-tokenizer student (HF format, servable by vLLM).

  python -m kd.train_student --data /mnt/tmp/qwen_mind/kd_data/teacher.jsonl \
      --student Qwen/Qwen3.5-0.8B --out /mnt/tmp/qwen_mind/students/run1 --epochs 2

GPU memory: 0.8B student, fp32 master weights + AdamW ~= 13 GB + activations. With the teacher
vLLM at --gpu-memory-utilization 0.84 only ~12 GB are free: run this while the teacher is
stopped or restarted with a lower utilization (e.g. 0.70). Nothing here stops vLLM for you.

Loss = W_KL * forward KL(teacher top-k + tail || student) + W_CE * CE(sampled token).
Held-out: the last --val-frac of records (by prompt index) are never trained on; top-1
agreement and KL on them are logged every --eval-every steps and written to metrics.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kd.losses import chunked_kd_loss, pack_topk  # noqa: E402
from store import replay  # noqa: E402


def load_seqs(path, tokenizer, max_ctx, max_targets):
    records = [json.loads(l) for l in open(path) if l.strip()]
    records.sort(key=lambda r: r.get("prompt_idx", 0))
    seqs, meta = replay.build_sequences(records, tokenizer, max_ctx=max_ctx, max_targets=max_targets)
    print(f"[data] {len(seqs)} sequences from {len(records)} records; skipped={meta['skipped']} "
          f"reasons={meta.get('skip_reasons')}", flush=True)
    return seqs


def step_loss(model, seq, device, w_kl, w_ce):
    inp = torch.tensor(seq["input_ids"] + [t["id"] for t in seq["targets"]], device=device)[None]
    L, n = len(seq["input_ids"]), len(seq["targets"])
    base = model.model if hasattr(model, "model") else model.base_model
    out = base(input_ids=inp, use_cache=False)
    h = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])[0, L - 1:L - 1 + n]
    tgt = torch.tensor([t["id"] for t in seq["targets"]], device=device)
    ids, lps = pack_topk(seq["targets"], device)
    return chunked_kd_loss(h, model.lm_head, tgt, ids, lps, w_kl=w_kl, w_ce=w_ce)


@torch.no_grad()
def evaluate(model, seqs, device):
    model.eval()
    tot = {"kl": 0.0, "ce": 0.0, "top1_agree": 0.0, "n": 0}
    for s in seqs:
        _, st = step_loss(model, s, device, 1.0, 0.0)
        for k in ("kl", "ce", "top1_agree"):
            tot[k] += st[k] * st["n"]
        tot["n"] += st["n"]
    model.train()
    return {k: tot[k] / max(tot["n"], 1) for k in ("kl", "ce", "top1_agree")} | {"tokens": tot["n"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--student", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--accum", type=int, default=8, help="sequences per optimizer step")
    ap.add_argument("--max-ctx", type=int, default=12288)
    ap.add_argument("--max-targets", type=int, default=8192)
    ap.add_argument("--w-kl", type=float, default=1.0)
    ap.add_argument("--w-ce", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(a.seed)
    device = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.student)
    # Load the full (text+vision) class so save_pretrained() keeps the original architecture
    # and the result is servable by vLLM exactly like the base checkpoint.
    model = AutoModelForImageTextToText.from_pretrained(a.student, dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    seqs = load_seqs(a.data, tok, a.max_ctx, a.max_targets)
    n_val = max(1, int(len(seqs) * a.val_frac))
    train, val = seqs[:-n_val], seqs[-n_val:]          # held-out = last prompts, never trained
    print(f"[data] train={len(train)} val={len(val)}", flush=True)

    params = [p for n, p in model.named_parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    total_steps = max(1, int(math.ceil(len(train) * a.epochs / a.accum)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    mlog = (out / "metrics.jsonl").open("a")
    base_eval = evaluate(model, val, device)
    print(f"[eval step 0 = base student] {base_eval}", flush=True)
    mlog.write(json.dumps({"step": 0, **base_eval}) + "\n"); mlog.flush()

    rng = random.Random(a.seed)
    step, seen = 0, 0
    order = []
    t0 = time.time()
    while step < total_steps:
        if not order:
            order = list(range(len(train))); rng.shuffle(order)
        acc_stats = []
        for _ in range(a.accum):
            if not order:
                break
            s = train[order.pop()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, st = step_loss(model, s, device, a.w_kl, a.w_ce)
            (loss / a.accum).backward()
            acc_stats.append(st); seen += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            kl = sum(x["kl"] for x in acc_stats) / len(acc_stats)
            ag = sum(x["top1_agree"] for x in acc_stats) / len(acc_stats)
            print(f"[step {step}/{total_steps}] kl={kl:.3f} agree={100 * ag:.1f}% lr={sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if step % a.eval_every == 0 or step == total_steps:
            ev = evaluate(model, val, device)
            print(f"[eval step {step}] {ev}", flush=True)
            mlog.write(json.dumps({"step": step, **ev}) + "\n"); mlog.flush()
    model.save_pretrained(out / "final", safe_serialization=True)
    tok.save_pretrained(out / "final")
    print(f"[done] saved {out / 'final'}  (serve: kd/serve_student.sh {out / 'final'})")


if __name__ == "__main__":
    main()
