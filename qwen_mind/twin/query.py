"""Ask the twin what it thinks.

Loads the trained MindTwin checkpoint, renders your prompt through the same
chat template Qwen uses, and lets the small model answer in its own voice —
plus its latent readouts (intent / confidence / effort).

Usage:
  python -m twin.query "what does the twin think about this repo?"
  python -m twin.query            # interactive REPL (lines starting with . quit)
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F

from store import replay
from tap import config
from .model import MindTwin


def load():
    ck = config.CKPT_DIR / "latest.pt"
    if not ck.exists():
        print(f"no checkpoint at {ck} — train first: python -m twin.train --offline --data data --steps 500")
        sys.exit(1)
    ckpt = torch.load(ck, map_location="cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MindTwin(
        ckpt["vocab"], d_model=ckpt["d_model"], n_layers=ckpt["n_layers"],
        n_heads=ckpt["n_heads"], max_seq=config.TWIN_MAX_SEQ,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tk = replay.load_tokenizer()
    return model, tk, device, ckpt


def _sample(logits, temperature=0.8, top_p=0.9):
    one_d = logits.dim() == 1
    if one_d:
        logits = logits.unsqueeze(0)
    logits = logits / max(temperature, 1e-4)
    probs = torch.softmax(logits, dim=-1)
    if top_p and top_p < 1.0:
        s, idx = torch.sort(probs, descending=True)          # sorted probs + their original positions
        cdf = torch.cumsum(s, dim=-1)
        keep = cdf <= top_p                                   # nucleus: all but the last kept token
        keep[torch.nonzero(keep).flatten()[:1]] = True        # always keep the top token
        s = torch.where(keep, s, torch.zeros_like(s))
        total = s.sum().clamp(min=1e-12)
        s = s / total
        probs = torch.zeros_like(probs).scatter_(1, idx, s)
    out = torch.multinomial(probs, 1)
    return out[0, 0].item()


def ask(model, tk, device, text, history, max_tokens=300, temperature=0.8, top_p=0.9, verbose=True):
    history.append({"role": "user", "content": text})
    ids = tk.apply_chat_template(history, add_generation_prompt=True, tokenize=True)
    try:
        ii = ids["input_ids"]
        if isinstance(ii, (list, tuple)) and ii and isinstance(ii[0], int):
            ids = list(ii)
        else:
            ids = list(ii[0])
    except (TypeError, KeyError, IndexError):
        ids = list(ids)
    if len(ids) > 6144:
        ids = ids[-6144:]
    x = torch.tensor([ids], device=device)
    seqlens = torch.tensor([x.shape[1]], device=device)
    with torch.no_grad():
        logits, ro = model(x, seqlens)
    intent_p = torch.softmax(ro["intent"][0], dim=-1)
    labels = MindTwin.INTENT_LABELS
    readout = {
        "intent": {labels[i]: round(intent_p[i].item(), 3) for i in range(len(labels))},
        "conf": round(ro["conf"][0].item(), 3),
        "effort": round(ro["effort"][0].item(), 3),
    }
    if verbose:
        print(f"[twin state] {readout}")
        print("[twin says]")

    generated = []
    t0 = time.time()
    with torch.no_grad():
        for _ in range(max_tokens):
            if x.shape[1] > config.TWIN_MAX_SEQ:
                break
            sl, sl2 = x.shape[1] - 1, x.shape[1]
            seqlens = torch.tensor([x.shape[1]], device=device)
            logits, _ = model(x, seqlens)
            nxt = _sample(logits[0, -1])
            generated.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
            if nxt == tk.eos_token_id:
                break
    text_out = tk.decode(generated, skip_special_tokens=True)
    dt = time.time() - t0
    if verbose:
        print(text_out)
        print(f"[{len(generated)} tokens in {dt:.1f}s @ {device}]")
        print()
    history.append({"role": "assistant", "content": text_out})
    return text_out, readout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*", help="one-shot prompt (empty for REPL)")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--system", default="You are MindTwin, a small model that learned from Qwen3.8. "
                                        "Answer in Qwen's style when you know the territory.")
    args = ap.parse_args()
    model, tk, device, _ = load()
    history = [{"role": "system", "content": args.system}]
    if args.prompt:
        ask(model, tk, device, " ".join(args.prompt), history,
            args.max_tokens, args.temperature, args.top_p)
        return
    print("MindTwin REPL — type a line; start with '.' to quit.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.startswith("."):
            break
        ask(model, tk, device, line, history, args.max_tokens, args.temperature, args.top_p)


if __name__ == "__main__":
    main()
