# qwen_mind — a live "thoughts-lab" for the Qwen3.8-27B-NVFP4 that serves OpenCode

**Full documentation:** `AGENTS.md` (briefing + ground rules) ·
`docs/tracker.md` (status / history / incidents) ·
`docs/tap_methodology.md` · `docs/twin_methodology.md` · `NOTES.md`
(plain-language).

The small random-init model is hooked onto the running Qwen through a
**transparent tap** between OpenCode and the local vLLM. While you use
OpenCode normally, every exchange is captured — prompt, completion,
Qwen3's **reasoning trace**, and **per-token top-k logprob distributions** —
and a small randomly-initialized transformer ("MindTwin") learns to mirror
Qwen's thinking in real time (or offline from the logs).

Design decision (owner, 2026-11-13): **live-only**. Raw hidden-state
experiments (Phase 2: `capture/`, `probes/`) are stubs — they'd require a
vLLM pause on this single-GPU box. The logprob stream is already a strong
proxy for internal computation (logits = W_out · hidden).

```
OpenCode ──► tap :8001 ──► vLLM :8000 (Qwen3.8-27B-NVFP4)
              │
              ▼
        data/tap_YYYY-MM-DD.jsonl   (prompt, completion, reasoning, logprobs)
              │
              ▼
   MindTwin (random-init ~165M transformer, online or offline)
```

## Layout

| path | what |
|------|------|
| `tap/server.py` | OpenAI-compatible passthrough proxy on `127.0.0.1:8001`; injects `logprobs`/`top_logprobs`; fail-open |
| `tap/logger.py` | daily JSONL under `data/`, 30-day retention |
| `tap/run.sh` | supervised start (auto-restart loop) |
| `store/replay.py` | JSONL → training sequences (chat-template tokenization, top-k packing) |
| `store/stats.py` | quick human stats on captured traffic |
| `twin/model.py` | MindTwin: random-init causal transformer (RoPE, SwiGLU), weight-tied head, intent/conf/effort readout heads |
| `twin/train.py` | trainer: `--online` (tails the tap logs) or `--offline` (replays data) |
| `twin/monitor.py` | live "how is Qwen thinking" readouts (confidence, hesitation, entropy, tool rate) |
| `twin/query.py` | ask the twin what it thinks; shows its latent readouts |
| `capture/`, `probes/` | Phase 2 stubs (activation capture + probes, deferred) |

## Quickstart

```bash
cd /mnt/tmp/B0336827/LLM-Benchmarking/qwen_mind
PY=/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python

# 1) tap (already running detached; restart if needed)
setsid nohup bash tap/run.sh </dev/null >/dev/null 2>&1 &
curl -s localhost:8001/healthz

# 2) traffic: use OpenCode normally (config points at the tap via
#    provider "vllm-rocinante-tap" in ~/.config/opencode/opencode.json)

# 3) monitor what Qwen is doing
$PY -m twin.monitor --last 20 --twin

# 4) train the twin offline on what was captured
$PY -m twin.train --offline --data data --steps 1000

# 5) keep it learning in the background
#    (setsid: detaches from the shell's process group so it survives)
setsid nohup $PY -m twin.train --online </dev/null >> logs/train_online.log 2>&1 &

# 6) ask it
$PY -m twin.query "how does the user's OpenCode setup work?"
```

## Record schema (data/tap_*.jsonl, one exchange per line)

```json
{
  "ts": "...", "session": "...", "model": "nvidia/Qwen3.8-27B-NVFP4",
  "request":  {"messages": [...], "tools": [...], "params": {...}},
  "response": {
    "text": "...",
    "reasoning_content": "...",           // Qwen3's thinking trace
    "tool_calls": [...],
    "finish_reason": "stop|tool|length",
    "usage": {...},
    "tokens": [{"t": "tok", "lp": -0.03, "k": [["tok2", -1.2], ...], "reasoning": true}]
  },
  "timing": {"ttft_s": ..., "e2e_s": ..., "completion_tokens": ..., "tok_s": ...}
}
```

## Ops

```bash
# tap status / logs
curl -s localhost:8001/healthz
tail -f logs/tap.log

# stop tap
#  NOTE: use the bracket trick so pkill's pattern doesn't match your own shell
pkill -f 'tap[.]server'

# stop online trainer
pkill -f 'twin[.]train'

# checkpoint
twin/ckpt/latest.pt (+ offsets.json for online tail position)
```

## Notes / gotchas (learned during build)

- The tap only binds 127.0.0.1. If it ever fails, OpenCode requests fall
  through to plain forwarding (fail-open); you can also flip the config
  back to the `vllm-rocinante` provider (direct :8000) at any time.
- `top_logprobs` is injected at k=20 (env `QWENMIND_TOP_K` to change).
- This vLLM build emits the thinking stream as `delta.reasoning` (not
  OpenAI's `delta.reasoning_content`); the tap captures both field names.
- Token ids are recovered at replay time by re-encoding token texts with the
  Qwen tokenizer; multi-id decodes are dropped from that position's top-k.
- `apply_chat_template(..., tokenize=True)` returns a `BatchEncoding` whose
  `input_ids` is a *flat* list in this transformers version (not batched);
  `store/replay.py` handles both shapes.
- The model's true vocab is 248320 (model config) — `tokenizer.vocab_size`
  reports only the 248044 base BPE vocab; chat-template special tokens
  (e.g. `
` = 248045) sit above it, so the twin's embedding uses the
  model-config vocab (`store/replay.py::model_vocab_size`).
- The checkpoint's chat template injects a "Reasoning effort is set to xhigh"
  instruction into system messages (the same text the harness uses on the
  serving model itself) — replay uses the identical template, so the twin
  sees exactly the tokens Qwen saw.
- Twin size: ~178M params (d=512, 12 layers, 8 heads, weight-tied, vocab
  248320). Tunable via `QWENMIND_TWIN_*` env vars.
- Daemons must be launched with `setsid nohup ... &` — a bare `nohup &`
  job dies when the launching shell's process group is cleaned up.
