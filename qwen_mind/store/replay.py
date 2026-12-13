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


SKIP_REASONS = ("empty", "template", "tokenize_mismatch", "missing_topk", "too_long")


def _tok_id(text):
    """vLLM with return_tokens_as_token_ids=true sends tokens as 'token_id:123'."""
    if isinstance(text, str) and text.startswith("token_id:"):
        try:
            return int(text[9:])
        except ValueError:
            return None
    return None


def seq_from_record(rec, tokenizer, max_ctx=4096, max_targets=4096, why=None):
    """Build one training sequence whose context is EXACTLY what the teacher saw.

    Returns None (and records the reason in `why`) instead of building a sequence with holes.
    The old version dropped tokens that did not re-encode to one id, skipped positions with no
    top-k, kept the LAST max_targets tokens after a prompt-only context, and left-truncated
    the prompt (losing system prompt + tools) -- each of which made the student condition on a
    prefix the teacher never saw, while `aligned` was forced to True.
    """
    def skip(reason):
        if why is not None:
            why[reason] = why.get(reason, 0) + 1
        return None

    req = rec.get("request") or {}
    resp = rec.get("response") or {}
    messages = req.get("messages")
    tokens = resp.get("tokens") or []
    if not messages or not tokens or rec.get("error"):
        return skip("empty")

    # render with the SAME template kwargs the client sent (thinking / effort change the prompt)
    params = {**(req.get("params") or {}), **req}       # tap stores them under request.params
    tmpl_kw = dict(params.get("chat_template_kwargs") or {})
    for k in ("enable_thinking", "reasoning_effort"):
        if params.get(k) is not None:
            tmpl_kw.setdefault(k, params[k])
    if resp.get("prompt_token_ids"):
        input_ids = list(resp["prompt_token_ids"])     # exact ids from vLLM: no re-templating
    else:
        try:
            out = tokenizer.apply_chat_template(
                normalize_messages(messages), tools=req.get("tools") or None,
                add_generation_prompt=True, tokenize=True, **tmpl_kw)
            ii = out["input_ids"] if hasattr(out, "keys") else out
            input_ids = list(ii[0]) if ii and isinstance(ii[0], (list, tuple)) else list(ii)
        except Exception:
            return skip("template")

    # target ids: exact ids from vLLM when available, else re-encode the WHOLE text and require
    # a 1:1 match (anything else means we cannot know which ids Qwen actually sampled)
    ids = [_tok_id(t.get("t")) for t in tokens]
    if all(i is not None for i in ids):
        target_ids = ids
    else:
        full_text = "".join(t.get("t") or "" for t in tokens)
        target_ids = tokenizer.encode(full_text, add_special_tokens=False) if full_text else []
        if len(target_ids) != len(tokens):
            return skip("tokenize_mismatch")

    targets = []
    for i, tok in enumerate(tokens):
        topk = []
        for text, lp in tok.get("k") or []:
            if lp is None:
                continue
            tid = _tok_id(text)
            if tid is None:
                enc = tokenizer.encode(text or "", add_special_tokens=False)
                tid = enc[0] if len(enc) == 1 else None
            if tid is not None:
                topk.append((tid, lp))
        if not topk:
            return skip("missing_topk")      # a hole would shift every later position
        targets.append({"id": target_ids[i], "lp": tok.get("lp"), "topk": topk,
                        "reasoning": bool(tok.get("reasoning"))})

    # Budget: keep the FULL prompt and the FIRST max_targets generated tokens, so the window is
    # contiguous with exactly the prefix the teacher conditioned on. Too long -> skip, not truncate.
    targets = targets[:max_targets]
    if len(input_ids) + len(targets) > max_ctx:
        return skip("too_long")

    return {
        "input_ids": input_ids,
        "targets": targets,
        "intent": _intent_label(rec),
        "conf": _mean_conf(tokens[: len(targets)]),
        "effort": math.log1p(sum(1 for t in tokens[: len(targets)] if t.get("reasoning"))),
        "n_reasoning_tokens": sum(1 for t in tokens if t.get("reasoning")),
        "n_tokens": len(tokens),
        "aligned": True,
    }


def build_sequences(records, tokenizer, max_ctx=4096, max_targets=4096, limit=None):
    seqs = []
    n_aligned = n_skipped = 0
    why = {}
    for rec in records:
        s = seq_from_record(rec, tokenizer, max_ctx=max_ctx, max_targets=max_targets, why=why)
        if s is None:
            n_skipped += 1
        else:
            n_aligned += 1 if s["aligned"] else 0
            seqs.append(s)
        if limit and len(seqs) >= limit:
            break
    return seqs, {"skipped": n_skipped, "aligned": n_aligned, "skip_reasons": why}
