"""Live readouts on the tapped stream — "how is Qwen thinking right now?"

Per-exchange stats from the tap logs (no model needed):
  tokens, reasoning tokens, tool calls, finish, ttft, tok/s,
  mean/min top-1 probability (hesitation), mean top-k entropy.
With --twin and a checkpoint: also reports the twin's top-1 agreement and
intent prediction on the latest exchange.

Usage:
  python -m twin.monitor [--last 50] [--twin]
"""
import argparse
import glob
import json
import math
import time
from pathlib import Path

from tap import config


def latest_file():
    files = sorted(glob.glob(str(config.DATA_DIR / "tap_*.jsonl")))
    return Path(files[-1]) if files else None


def load_last(path, n):
    recs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs[-n:]


def topk_entropy(tk_entries):
    """Entropy (nats) over the observed top-k distribution, mass-normalized."""
    h = 0.0
    m = 0.0
    for _, lp in tk_entries:
        if lp is None:
            continue
        p = math.exp(lp)
        m += p
    if m <= 0:
        return None
    for _, lp in tk_entries:
        if lp is None:
            continue
        p = math.exp(lp) / m
        h -= p * math.log(p)
    return h


def analyze(rec):
    resp = rec.get("response") or {}
    tokens = resp.get("tokens") or []
    p1s, hs, hes = [], [], 0
    for tok in tokens:
        k = tok.get("k") or []
        if tok.get("lp") is not None:
            p1 = math.exp(min(0.0, tok["lp"]))
            p1s.append(p1)
            if p1 < 0.5:
                hes += 1
        h = topk_entropy(k)
        if h is not None:
            hs.append(h)
    n_reason = sum(1 for t in tokens if t.get("reasoning"))
    timing = rec.get("timing") or {}
    return {
        "ts": rec.get("ts"),
        "model": rec.get("model"),
        "n_tokens": len(tokens),
        "n_reasoning": n_reason,
        "n_tools": len(resp.get("tool_calls") or []),
        "finish": resp.get("finish_reason"),
        "aborted": rec.get("aborted", False),
        "mean_top1": round(sum(p1s) / len(p1s), 3) if p1s else None,
        "min_top1": round(min(p1s), 3) if p1s else None,
        "hesitation_tokens": hes,
        "mean_topk_entropy": round(sum(hs) / len(hs), 3) if hs else None,
        "reasoning_share": round(n_reason / len(tokens), 3) if tokens else 0.0,
        "ttft_s": timing.get("ttft_s"),
        "tok_s": timing.get("tok_s"),
        "resp_text_len": len(resp.get("text") or ""),
        "reasoning_len": len(resp.get("reasoning_content") or ""),
    }


def twin_readouts(recent_recs, max_ctx=2048):
    """Run the twin on the newest usable exchange; report agreement + readouts."""
    import torch
    from store import replay
    from twin.model import MindTwin
    from twin.train import select_device

    ck = config.CKPT_DIR / "latest.pt"
    if not ck.exists():
        return {"error": "no twin checkpoint yet (twin/ckpt/latest.pt)"}
    ckpt = torch.load(ck, map_location="cpu")
    device = select_device("auto")
    model = MindTwin(
        ckpt["vocab"], d_model=ckpt["d_model"], n_layers=ckpt["n_layers"],
        n_heads=ckpt["n_heads"], max_seq=config.TWIN_MAX_SEQ,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tk = replay.load_tokenizer()
    seq = None
    for rec in reversed(recent_recs[-20:]):
        seq = replay.seq_from_record(rec, tk, max_ctx=max_ctx, max_targets=2048)
        if seq is not None:
            break
    if seq is None:
        return {"error": "recent records not usable by twin"}
    import torch.nn.functional as F

    input_ids = torch.tensor(seq["input_ids"], device=device)
    tgt_ids = torch.tensor([t["id"] for t in seq["targets"]], device=device)
    full = torch.cat([input_ids, tgt_ids]).unsqueeze(0)  # (1, T)
    seqlens = torch.tensor([full.shape[1]], device=device)
    with torch.no_grad():
        logits, ro = model(full, seqlens)
    L = input_ids.numel()
    sl = slice(L - 1, L - 1 + len(seq["targets"]))
    pred = logits[0, sl].argmax(dim=-1)
    agree = (pred == tgt_ids).float().mean().item()
    intent_p = torch.softmax(ro["intent"][0], dim=-1)
    labels = MindTwin.INTENT_LABELS
    return {
        "twin_top1_agree": round(agree, 3),
        "twin_intent": {labels[i]: round(intent_p[i].item(), 3) for i in range(len(labels))},
        "twin_conf": round(ro["conf"][0].item(), 3),
        "twin_effort": round(ro["effort"][0].item(), 3),
        "qwen_intent_label": seq["intent"],
        "qwen_conf": seq["conf"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=50)
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--json", action="store_true", help="emit JSON only (for piping)")
    args = ap.parse_args()

    f = latest_file()
    if f is None:
        print("no tap data yet — is the tap running and has OpenCode talked to Qwen?")
        return
    recs = load_last(f, args.last)
    if not recs:
        print(f"tap file {f} is empty")
        return

    rows = [analyze(r) for r in recs]
    out_rows = rows
    twin_info = None
    if args.twin:
        twin_info = twin_readouts(recs)

    if args.json:
        print(json.dumps({"file": str(f), "rows": out_rows, "twin": twin_info}, indent=2))
        return

    print(f"== qwen_mind monitor — last {len(rows)} exchanges from {f.name} ==")
    hdr = (f"{'time':20s} {'tok':>5s} {'rsn':>5s} {'tool':>4s} {'fin':12s} {'meanP1':>7s} "
           f"{'minP1':>6s} {'hesit':>5s} {'entH':>5s} {'ttft':>6s} {'tok/s':>6s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{(r['ts'] or '')[11:21]:20s} {r['n_tokens']:5d} {r['n_reasoning']:5d} "
              f"{r['n_tools']:4d} {(r['finish'] or '?'):12s} "
              f"{str(r['mean_top1']):>7s} {str(r['min_top1']):>6s} {r['hesitation_tokens']:5d} "
              f"{str(r['mean_topk_entropy']):>5s} {str(r['ttft_s']):>6s} {str(r['tok_s']):>6s}")

    if args.twin and twin_info:
        print()
        print("== twin readout on latest exchange ==")
        print(json.dumps(twin_info, indent=2))

    # persist
    out = config.DATA_DIR / f"monitor_{time.strftime('%Y%m%d')}.jsonl"
    with open(out, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
