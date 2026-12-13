"""Quick human stats on captured tap traffic.

Usage:
  python -m store.stats [--last 200] [--file data/tap_2026-11-13.jsonl]
"""
import argparse
import glob
import json
import math
from pathlib import Path

from tap import config


def top1_entropy_stats(tokens):
    p1s, hs = [], []
    for tok in tokens:
        if tok.get("lp") is not None:
            p1s.append(math.exp(min(0.0, tok["lp"])))
        k = tok.get("k") or []
        mass = sum(math.exp(lp) for _, lp in k if lp is not None)
        if mass > 0:
            hs.append(-sum(math.exp(lp) / mass * math.log(math.exp(lp) / mass)
                           for _, lp in k if lp is not None))
    return p1s, hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=200)
    ap.add_argument("--file", default=None)
    args = ap.parse_args()

    if args.file:
        files = [args.file]
    else:
        files = sorted(glob.glob(str(config.DATA_DIR / "tap_*.jsonl")))
    if not files:
        print("no tap data found")
        return

    recs = []
    for f in files:
        with open(f) as fh:
            recs.extend(json.loads(l) for l in fh if l.strip())
    recs = recs[-args.last:]
    n = len(recs)
    tot_tokens = tot_reason = tot_tools = 0
    p1_all, ent_all = [], []
    ttfts, toks = [], []
    finishes = {}
    aborted = 0
    for r in recs:
        resp = r.get("response") or {}
        tokens = resp.get("tokens") or []
        tot_tokens += len(tokens)
        tot_reason += sum(1 for t in tokens if t.get("reasoning"))
        tot_tools += len(resp.get("tool_calls") or [])
        p1, h = top1_entropy_stats(tokens)
        p1_all.extend(p1)
        ent_all.extend(h)
        finishes[resp.get("finish_reason") or "?"] = finishes.get(resp.get("finish_reason") or "?", 0) + 1
        aborted += 1 if r.get("aborted") else 0
        t = r.get("timing") or {}
        if t.get("ttft_s"):
            ttfts.append(t["ttft_s"])
        if t.get("tok_s"):
            toks.append(t["tok_s"])

    def m(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    print(f"== qwen_mind stats: last {n} exchanges ==")
    print(f"exchanges          : {n}  (aborted={aborted})")
    print(f"generated tokens   : {tot_tokens}")
    print(f"reasoning tokens   : {tot_reason} ({100 * tot_reason / max(1, tot_tokens):.1f}%)")
    print(f"tool calls         : {tot_tools}")
    print(f"finish reasons     : {finishes}")
    print(f"mean top-1 prob    : {m(p1_all)}")
    print(f"mean top-k entropy : {m(ent_all)} nats (over observed top-20)")
    print(f"mean ttft          : {m(ttfts)} s")
    print(f"mean tok/s         : {m(toks)}")


if __name__ == "__main__":
    main()
