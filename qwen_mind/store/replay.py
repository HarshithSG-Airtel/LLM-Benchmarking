"""Turn tapped JSONL records into training sequences for the twin.

A sequence is:
  context  = chat-template-rendered prompt (+ Qwen's generated prefix as we go)
  targets  = Qwen's actual next-token distribution at each generated position
             (top-k logprobs captured by the tap) + the sampled token id.
"""
import glob
import json
import math
import os
from pathlib import Path

from tap import config

_REFUSE_PATTERNS = [
    "i can't", "i cannot", "i'm unable", "i am unable", "i won't",
    "i can not", "sorry, i can", "not able to", "i do not have the ability",
]


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.MODEL_SNAPSHOT)


def model_vocab_size(tokenizer):
    """True vocab size: model config may exceed tokenizer.vocab_size
    (chat-template special tokens have higher ids)."""
    try:
        cfg = json.load(open(os.path.join(config.MODEL_SNAPSHOT, "config.json")))
        def find(d):
            if isinstance(d, dict):
                if "vocab_size" in d:
                    return d["vocab_size"]
                for v in d.values():
                    r = find(v)
                    if r:
                        return r
            return None
        v = find(cfg)
        if v:
            return int(v)
    except Exception:
        pass
    return max(tokenizer.vocab_size, max(tokenizer.get_vocab().values()) + 1)


def load_records(path):
    """Yield records from one file or all files in a directory (sorted)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(glob.glob(str(p / "tap_*.jsonl")))
        for f in files:
            yield from load_records(f)
        return
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _intent_label(rec):
    resp = rec.get("response") or {}
    text = (resp.get("text") or "").lower()
    if resp.get("tool_calls"):
        return "tool"
    head = text[:240]
    for pat in _REFUSE_PATTERNS:
        if pat in head:
            return "refuse"
    if resp.get("finish_reason") == "stop" and len(text) < 500 and text.rstrip().endswith("?"):
        return "clarify"
    return "answer"


def _mean_conf(tokens):
    ps = []
    for tok in tokens:
        if tok.get("lp") is not None:
            ps.append(math.exp(min(0.0, tok["lp"])))
    return sum(ps) / len(ps) if ps else None


def normalize_messages(messages):
    """Make captured OpenAI-style messages safe for the Qwen chat template.

    OpenAI carries assistant ``tool_calls[*].function.arguments`` as a JSON
    *string*; the Qwen3 chat template expects a *mapping* — it runs
    ``|items`` over it (template line: ``for args_name, args_value in
    tool_call.arguments|items``). vLLM parses the string before templating
    the live request, so the engine never sees this, but raw replay raises
    ``TypeError: Can only get item pairs from a mapping`` and the whole
    record was silently dropped (2026-11-16 incident: 15/17 real user
    records unusable). Parse the string into a dict here; unparseable
    arguments (e.g. the record was cut off) become an empty dict, which
    the template renders as a tool call with no parameters.
    """
    import copy
    msgs = copy.deepcopy(messages)
    for m in msgs:
        tcs = m.get("tool_calls") if isinstance(m, dict) else None
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                continue
            a = fn.get("arguments")
            if isinstance(a, str):
                try:
                    fn["arguments"] = json.loads(a)
                except (json.JSONDecodeError, TypeError):
                    fn["arguments"] = {}
    return msgs


def seq_from_record(rec, tokenizer, max_ctx=4096, max_targets=4096):
    """Build one training sequence from a tapped record. Returns None if unusable."""
    req = rec.get("request") or {}
    resp = rec.get("response") or {}
    messages = req.get("messages")
    tokens = resp.get("tokens") or []
    if not messages or not tokens or rec.get("error"):
        return None

    tools = req.get("tools")
    try:
        out = tokenizer.apply_chat_template(
            normalize_messages(messages), tools=tools or None,
            add_generation_prompt=True, tokenize=True)
        try:
            ii = out["input_ids"]
            if isinstance(ii, (list, tuple)) and ii and isinstance(ii[0], int):
                input_ids = list(ii)
            else:
                input_ids = list(ii[0])
        except (TypeError, KeyError, IndexError):
            input_ids = list(out)
    except Exception:
        return None

    # map generated token texts -> token ids
    full_text = "".join(t.get("t") or "" for t in tokens)
    target_ids = tokenizer.encode(full_text, add_special_tokens=False) if full_text else []
    aligned = len(target_ids) == len(tokens)
    if not aligned:
        # per-entry fallback: keep only entries that encode to exactly one id
        target_ids = []
        keep = []
        for t in tokens:
            enc = tokenizer.encode(t.get("t") or "", add_special_tokens=False)
            if len(enc) == 1:
                target_ids.append(enc[0])
                keep.append(t)
        tokens = keep
        aligned = True
    if not target_ids:
        return None

    targets = []
    for i, tok in enumerate(tokens):
        topk = []
        for text, lp in tok.get("k") or []:
            if lp is None:
                continue
            enc = tokenizer.encode(text or "", add_special_tokens=False)
            if len(enc) == 1:
                topk.append((enc[0], lp))
        if not topk:
            continue
        targets.append({
            "id": target_ids[i],
            "lp": tok.get("lp"),
            "topk": topk,
            "reasoning": bool(tok.get("reasoning")),
        })
    if not targets:
        return None

    # Window the exchange to the budget. Targets alone must fit WITH some
    # context left (n_ctx <= 0 previously fell through: input_ids[-0:]
    # keeps the WHOLE context, silently breaking the budget). Take the
    # LAST max_targets tokens (the most recent generation) so the window
    # is contiguous with the left-truncated context.
    if len(targets) > max_targets:
        targets = targets[-max_targets:]
    n_ctx = max_ctx - len(targets)
    if n_ctx <= 0:
        return None
    if len(input_ids) > n_ctx:
        input_ids = input_ids[-n_ctx:]

    return {
        "input_ids": input_ids,
        "targets": targets,
        "intent": _intent_label(rec),
        "conf": _mean_conf(tokens),
        "effort": math.log1p(sum(1 for t in tokens if t.get("reasoning"))),
        "n_reasoning_tokens": sum(1 for t in tokens if t.get("reasoning")),
        "n_tokens": len(tokens),
        "aligned": aligned,
    }


def build_sequences(records, tokenizer, max_ctx=4096, max_targets=4096, limit=None):
    seqs = []
    n_aligned = n_skipped = 0
    for rec in records:
        s = seq_from_record(rec, tokenizer, max_ctx=max_ctx, max_targets=max_targets)
        if s is None:
            n_skipped += 1
        else:
            n_aligned += 1 if s["aligned"] else 0
            seqs.append(s)
        if limit and len(seqs) >= limit:
            break
    return seqs, {"skipped": n_skipped, "aligned": n_aligned}
