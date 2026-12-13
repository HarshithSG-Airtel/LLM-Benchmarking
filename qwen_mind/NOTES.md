# qwen_mind — how it works, what's saved, and how to change things

## Read first
- `AGENTS.md` — agent briefing: ground rules, running daemons, the 9 known
  pitfalls, orchestrator & delegation conventions.
- `docs/tracker.md` — dated project log: status, the 2026-11-13 build day,
  the 2026-11-16 incident + fixes, live stats.
- `docs/tap_methodology.md` — one-page tap methodology (record schema
  verbatim, design decisions, ops, open issues).
- `docs/twin_methodology.md` — one-page twin methodology (architecture, the
  loss verbatim, training protocol, current results, open issues).

A self-contained explanation for anyone (human or future AI session) who wants
to understand this setup or modify it without rebuilding.
Written 2026-11-13, by the build session. Start here before touching anything.

## The one-paragraph version

Your OpenCode talks to the local Qwen3.8-27B (vLLM on port 8000). A small
**tap** program sits in the middle (port 8001): it passes every request
through unchanged, but also *copies* everything it sees to local JSONL files
— including Qwen's hidden "thinking" (reasoning) text and its per-token
probability rankings (logprobs), which the model API normally never shows.
A second program, the **twin** (a 178M-parameter neural network built from
random scratch), reads those files and trains itself to predict the same
things Qwen does. The monitor and query tools let you inspect both.

```
You (OpenCode)
   │  (config default provider = "vllm-rocinante-tap")
   ▼
TAP  127.0.0.1:8001          ← transparent copy; adds logprob request
   │  forwards verbatim (SSE streaming)
   ▼
vLLM  127.0.0.1:8000         ← Qwen3.8-27B-NVFP4, the real model
   │
   └► data/tap_YYYY-MM-DD.jsonl   (one JSON line per exchange)
            │
            ▼
   MindTwin (random-init 178M transformer)  ← trains online from the same files
            │
            ├─► monitor.py  ("how is Qwen thinking right now")
            └─► query.py    ("what does the twin think")
```

## What is saved where

| Path | Contents | Written by | If it's lost |
|---|---|---|---|
| `data/tap_YYYY-MM-DD.jsonl` | **The raw treasure.** One JSON line per OpenCode↔Qwen exchange: full prompt (messages+tools), completion text, reasoning trace, every generated token with its top-20 probability list, finish reason, timings. | the tap, live | nothing — it's just a log; recaptures on next sessions |
| `data/monitor_YYYYMMDD.jsonl` | Monitor's per-exchange summary lines (append-only). | `monitor.py` | nothing |
| `twin/ckpt/latest.pt` | Twin's weights + optimizer state + step count (~2 GB). This is the trained brain. | `train.py` every ~5 min / 25 steps | twin goes back to random; retrain offline (slow) |
| `twin/ckpt/offsets.json` | How far the online trainer has read in each tap file (so it doesn't retrain the same data after restart). | `train.py --online` | worst case: retrains old data once (harmless) |
| `logs/tap.log` | Tap supervisor + tap errors. | `tap/run.sh` | nothing |
| `logs/train.log`, `logs/train_online.log` | Every training step: losses, top-1 agreement, timing. | `train.py` | nothing |
| `.gitignore` | Keeps `data/ logs/ twin/ckpt/` out of git (but they're on disk). | — | — |

**Survival:** all of the above survive tap/trainer crashes and machine
reboots (it's plain files). What does NOT survive a reboot: the running
processes. Restart recipe below.

**Retention:** the tap auto-deletes capture files older than 30 days
(`RETENTION_DAYS` in `tap/config.py`). Checkpoints are NOT versioned — only
`latest.pt` is kept; copy it if you want a snapshot (`cp twin/ckpt/latest.pt
some-backup.pt`).

## The record format (what's inside each tap line)

```jsonc
{
  "ts": "2026-11-13T14:41:31+0000",      // when
  "session": null,                        // session header if OpenCode sends one
  "model": "nvidia/Qwen3.8-27B-NVFP4",
  "stream": true,
  "aborted": false,                       // true if the client hung up mid-stream
  "error": null,                          // non-null if upstream errored
  "request": {
    "messages": [ ... ],                  // the full conversation as sent
    "tools":  [ ... ],                    // tool schemas (or null)
    "params": { "temperature": ..., "max_tokens": ..., "stream": ... }
  },
  "response": {
    "text": "...",                        // the visible answer
    "reasoning_content": "...",           // Qwen3's THOUGHTS (the interesting part)
    "tool_calls": [ {id, function:{name, arguments}} ],
    "finish_reason": "stop" | "tool_calls" | "length",
    "usage": { completion_tokens: ..., prompt_tokens: ... },
    "tokens": [                           // EVERY generated token:
      { "t": " need",                     //   token text
        "lp": -9.2e-06,                   //   log-probability of the token Qwen chose
        "k": [[" need", -9.2e-06],         //   top-20: [token, logprob] Qwen would
              [" Need", -12.5], ... ],    //   have chosen (its full "hesitation" profile)
        "reasoning": true }               //   true while inside the thinking block
    ]
  },
  "timing": { "ttft_s": 0.045, "e2e_s": 2.13, "completion_tokens": 133, "tok_s": 62.5 }
}
```

Quick-look one-liners:
```bash
PY=/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python
# every prompt asked today (user turns only):
$PY -c "
import json,glob
for l in open(sorted(glob.glob('data/tap_*.jsonl'))[-1]):
    r=json.loads(l)
    for m in r['request']['messages']:
        if m['role']=='user': print('>', m['content'][:120].replace(chr(10),' '))"
# what Qwen was thinking on the last exchange:
$PY -c "
import json; r=[json.loads(l) for l in open('data/tap_2026-11-13.jsonl') if l.strip()][-1]
print(r['response']['reasoning_content'][:2000])"
```

## How each piece works (plain language)

**`tap/server.py`** — an OpenAI-compatible HTTP server. For each
`/v1/chat/completions` request it (1) silently adds `logprobs=true,
top_logprobs=20` so vLLM returns the probability rankings, (2) streams the
response back to OpenCode byte-for-byte as it arrives, (3) reconstructs the
full answer + thinking + probabilities in memory and writes one JSON line.
If anything in step 3 breaks, it still delivers step 2 (fail-open). Bind:
127.0.0.1 only. **Change nothing here unless you know FastAPI/httpx.**

**`tap/logger.py`** — opens `data/tap_<today>.jsonl`, appends lines, deletes
files older than 30 days. Boring on purpose.

**`store/replay.py`** — the translator between raw records and training
data. It re-renders each record's messages with the *exact* Qwen chat
template (so the twin sees identical tokens to Qwen), re-encodes the
generated token texts back into token ids (the API returns text, not ids),
and bundles per-token top-k probabilities. Skips records it can't parse.
**If you add new fields to records, this is where they become training signal.**

**`twin/model.py`** — the small brain: standard causal transformer (12
layers, dim 512, RoPE positions, SwiGLU), weights shared between input
embedding and output head (that's how it stays ~178M despite a 248320
vocab). Three extra "readout heads" on the final hidden state predict:
intent (answer/tool/clarify/refuse), confidence (0-1), effort (how much
thinking, in log1p tokens). **All random at init — no pretrained weights —
that's the experiment.**

**`twin/train.py`** — the trainer. Per sequence it minimizes:
`KL(twin's distribution ‖ Qwen's top-20 distribution)  [weight 1.0]
+ CE against the token Qwen actually sampled                    [0.5]
+ intent classification  [0.1]  + confidence MSE  [0.1]  + effort MSE  [0.1]`
`--online` tails the tap files and steps as new exchanges land (resumes
from `offsets.json`, saves every 25 steps / 5 min). `--offline` replays
files to burn in compute. Weights are env vars in `tap/config.py`
(`QWENMIND_W_*`).

**`twin/monitor.py`** — pure analysis, no model: per-exchange confidence,
hesitation count, entropy, reasoning share, tool rate; `--twin` adds the
twin's predictions on the newest usable exchange.

**`twin/query.py`** — loads the checkpoint, renders your prompt through the
same template, lets the twin generate in its own voice, prints its latent
readouts.

## Common change recipes

- **Top-k of captured probabilities**: `QWENMIND_TOP_K=40 bash tap/run.sh`
  (default 20). More k = richer signal, bigger files.
- **Bigger/smaller twin**: `QWENMIND_TWIN_D`, `_LAYERS`, `_HEADS` env vars —
  but you must `rm twin/ckpt/latest.pt` and retrain (architecture changed).
- **Change loss weights / lr**: `tap/config.py` (`W_*` constants) and the
  `AdamW(..., lr=3e-4)` line in `train.py`.
- **New intent label or heuristic**: `store/replay.py:: _intent_label()`
  (regex-ish rules) + `INTENT_LABELS` in `twin/model.py` (keep the two in
  sync; checkpoint intent-head width follows the label count).
- **Inspect raw data**: the one-liners above, or `jq` if you install it.
- **Retrain offline from everything captured**:
  `$PY -m twin.train --offline --data data --steps 20000`
  (takes GPU; the online trainer will then resume from the saved checkpoint).
- **Back up the trained twin**: `cp twin/ckpt/latest.pt ~/backups/$(date +%F).pt`
- **Kill/restart one daemon**: see "Ops" below (bracket trick matters!).

## Ops — restart after reboot (or if daemons die)

```bash
cd /mnt/tmp/B0336827/LLM-Benchmarking/qwen_mind
PY=/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python

# 1) the tap (supervised, auto-restarts itself)
setsid nohup bash tap/run.sh </dev/null >/dev/null 2>&1 &
sleep 2 && curl -s localhost:8001/healthz          # expect ok:true, upstream_ok:true

# 2) the online trainer (resumes from twin/ckpt/, remembers where it read)
setsid nohup $PY -m twin.train --online </dev/null >> logs/train_online.log 2>&1 &
sleep 5 && tail -3 logs/train_online.log           # expect "[online] tailing tap logs"
```
`setsid` is essential — without it the daemons die when the launching
shell's process group is cleaned up (this bit the build session).

Stop (bracket trick so pkill doesn't match your own shell):
```bash
pkill -f 'twin[.]train'      # stop trainer
pkill -f 'tap[.]server'      # stop tap (supervisor respawns it in 2s!)
pkill -f 'tap[.]run'         # stop the supervisor itself too
```

## Known quirks (learned the hard way, kept for the next person)

1. **`delta.reasoning`, not `delta.reasoning_content`** — this vLLM build
   emits the thinking stream under `reasoning`. The tap accepts both names.
2. **`apply_chat_template(tokenize=True)` returns a `BatchEncoding`** whose
   `input_ids` is a *flat list* in this transformers version (not a dict of
   batched lists). `store/replay.py` handles both shapes; don't "simplify" it.
3. **Vocab is 248320, not `tokenizer.vocab_size` (248044)** — chat-template
   special tokens (e.g. `
` = 248045) sit above the base BPE vocab.
   `model_vocab_size()` in `store/replay.py` resolves the truth from the
   model config. Using the smaller number causes out-of-range embedding
   crashes.
4. **The model's chat template injects "Reasoning effort is set to xhigh..."
   into every system message** (variables: `enable_thinking`,
   `reasoning_effort`, default xhigh). This is the same sentence that appears
   in the serving harness's own system prompt (we run on this model) — which
   briefly looked like a self-leak. It is not. Replay uses the identical
   template, so the twin trains on exactly the tokens Qwen saw.
5. **Token ids come from re-encoding token text** — the API returns token
   strings, not ids. A token that re-encodes to >1 id is dropped from that
   position's top-k (alignment is logged in train output as `aligned=x/y`).
6. **Logprob math**: `lp` values are natural log-probs of the full softmax
   (so they sum to ~1 across the vocab). The distillation loss reconstructs
   the full distribution from top-k + the implied "rest" mass (see
   `sequence_loss` in `twin/train.py`).
7. **`tool_calls` arguments: string vs mapping (2026-11-16 incident)** —
   OpenAI records carry assistant `tool_calls[*].function.arguments` as a
   JSON *string*; the Qwen3 chat template runs `tool_call.arguments|items`
   and expects a *mapping*. vLLM parses the string before templating live
   requests, so the engine never sees the mismatch — raw replay raised
   `TypeError: Can only get item pairs from a mapping` and
   `seq_from_record`'s bare except silently dropped the record (15 of 17
   real user records on 2026-11-16 — every record with an assistant
   tool_calls turn in its prompt). `normalize_messages()` in
   `store/replay.py` is the fix (deepcopy + `json.loads` each arguments
   string into a dict; unparseable → `{}`). Don't remove it.
8. **A running trainer cannot see code edits** — Python loads
   `twin/train.py` / `store/replay.py` at process start. After fixing
   either file you must restart the trainer: bracket-trick
   `pkill -f 'twin[.]train'`, then the `setsid nohup` restart from "Ops"
   above (it resumes from `latest.pt` + `offsets.json` — nothing lost).
9. **OpenCode sessions started before a config change bypass the tap
   entirely** — `opencode.json` is read at process start. A config switch
   only affects sessions started afterwards; a running instance keeps
   going direct to :8000 and its traffic is NOT captured. (This is why
   the tap had zero captures from 2026-11-13 → 2026-11-16 until the user
   fully restarted OpenCode.)

## What's NOT built (deliberately)

`capture/` and `probes/` are stubs for Phase 2 (raw hidden-activation
experiments). Owner decision 2026-11-13: keep it live-only; activation work
would need a vLLM pause on the single-GPU box and is deferred. The stub
READMEs describe the plan if it's ever wanted.

## Status as of 2026-11-13 (build day)

- Tap + supervisor + online trainer running; ~5 exchanges captured (437
  tokens, 55% reasoning, 1 tool call).
- Twin at step ~14: KL 12.6→9.9, top-1 agreement ~3-8%, intent already
  classifying correctly. Expect it to need days of real traffic to be
  genuinely useful; monitor + logs are useful from day one.
- OpenCode config: default provider is `vllm-rocinante-tap`
  (`~/.config/opencode/opencode.json`); sessions started before the change
  (like the build session itself) still go direct to :8000 and are NOT
  captured. New sessions are captured automatically.

## Status as of 2026-11-16 (first real traffic + incident day)

- Real traffic flowing: the user fully restarted OpenCode ~06:34 UTC (the
  running instance predated the 2026-11-13 config switch and went direct
  to :8000 — quirk 9 above). 44 records on disk by 06:56 (40 from today;
  `tap_2026-11-16.jsonl` ≈ 40 MB and growing — ~1 MB per exchange at
  top-k=20). First real exchange: 3,957 tokens / 2,058 reasoning (52%) /
  ending in a tool call.
- INCIDENT found while writing docs: 15 of 17 real user records were
  silently unusable for training — the chat template's
  `tool_call.arguments|items` expects a mapping, OpenAI records carry a
  JSON string. Fixed with `store/replay.py::normalize_messages()`
  (quirk 7); verified: 4/4 (11-13) + 21/22 (11-16) records usable.
- Online-drain partial-line race + context-budget guard fixed in
  `twin/train.py`; `--max-targets` default 4096 → 2048. Trainer restarted
  06:48 UTC (old pre-fix pid stopped, `offsets.json` deleted so the
  dropped records get re-learned, resumed from `latest.pt` at step 15).
- Trainer at step 22 by 06:56 (step 16 = first real record, 170.6 s under
  GPU contention; steps 17–22 on the backlog batch, 10–47 s each); KL
  ~12.6 → ~10.3, top1_agree ~1–7%. Expect days of real traffic for
  genuine usefulness.
- Full incident record + live stats: `docs/tracker.md`
  ("### Current (2026-11-16)").
