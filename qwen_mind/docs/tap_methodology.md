# tap — Methodology: transparent capture of OpenCode↔Qwen traffic

One-page reference for the thought-tap (built 2026-11-13; first real
traffic 2026-11-16). Source of truth: **`tap/server.py`** (plus
`tap/logger.py` for the store, `tap/config.py` for knobs). Read-only on
the live system; the capture itself is append-only.

| | |
|---|---|
| **Purpose** | Transparently capture every OpenCode↔Qwen exchange — prompt, completion, Qwen3's reasoning trace, and the per-token top-20 logprob distribution — into daily JSONL files, without changing what the model sees or what OpenCode receives. |
| **Inputs** | OpenAI-compatible HTTP on `127.0.0.1:8001` (OpenCode's default provider `vllm-rocinante-tap`); upstream vLLM `http://127.0.0.1:8000/v1`. |
| **Output** | `data/tap_YYYY-MM-DD.jsonl` (one JSON line per exchange, 30-day retention) + the `GET /healthz` status endpoint. |

## 1. How it works
- **logprob/top_logprobs injection, only when absent**: `logprobs=true`
  and `top_logprobs=QWENMIND_TOP_K` (default 20) are added to the request
  body only if the client did not set them; everything else — messages,
  tools, sampling params — is forwarded verbatim.
- **SSE byte-faithful passthrough**: streaming responses are relayed
  line-by-line as they arrive (the first `data:` line starts the TTFT
  clock); the tap parses chunks in parallel to build the record but
  never delays, reorders, or alters delivery. Non-streaming responses
  are returned byte-for-byte after being parsed.
- **Fail-open semantics**: any tap-side error (body parse failure, log
  write failure) falls back to plain forwarding — the client always gets
  the upstream's answer; the record is still written when possible.
  Upstream non-200 responses are forwarded as-is and logged as a record
  with `error` = first 2000 chars of the error body.
- **127.0.0.1 only**: the server binds loopback only; there is no
  per-request auth (loopback-only is the mitigation — see AGENTS.md
  HARD ground rules).
- **Aborts and upstream errors are logged too**: if the client hangs up
  mid-stream, the record is written with `aborted=true` and whatever was
  captured (0-token records are normal and by design); upstream errors
  land as `error` records.
- **Supervised**: `tap/run.sh` runs a restart loop (2 s backoff) and
  must itself be launched with `setsid nohup`.

## 2. Record schema (data/tap_*.jsonl, one exchange per line)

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

Notes: `n` (per-file request counter, added by the logger) is present in
file records but not shown above; `params` keeps only the sampling keys
the tap cares about; `arguments` in captured `tool_calls` is the raw
accumulated JSON *string* (see the `normalize_messages()` incident —
`docs/twin_methodology.md` §2).

## 3. Design decisions
- **Why top-20 logprobs are a strong proxy for internal computation**:
  the output logits at each position are `W_out · hidden` — the token
  distribution is a linear readout of the final hidden state. Capturing
  it (plus the sampled token) captures most of what any head can say
  about that position, without touching the engine. Owner decision
  2026-11-13: live-only, no vLLM pause on the single-GPU box — raw
  activation capture is the deferred Phase 2 in `capture/` + `probes/`.
- **Daily JSONL, append-only**: one file per day, line-buffered, one
  record per exchange (aborted/error included). A crash loses at most
  the in-flight record, and the online trainer's complete-lines-only
  drain (`docs/twin_methodology.md` §4) makes partial lines safe.
- **30-day retention, lazy prune**: `TapLogger.prune()` deletes
  `tap_*.jsonl` files older than `RETENTION_DAYS` (30) on an hourly
  check — the size is tuned by traffic, not by the tap.
- **Env overrides** — every knob is a `QWENMIND_*` env var in
  `tap/config.py`: `QWENMIND_TAP_PORT` (8001), `QWENMIND_UPSTREAM`
  (http://127.0.0.1:8000/v1), `QWENMIND_TOP_K` (20),
  `QWENMIND_RETENTION_DAYS` (30), `QWENMIND_MODEL_DIR`,
  `QWENMIND_SERVED_MODEL`, twin shape `QWENMIND_TWIN_{D,LAYERS,HEADS,
  MAXSEQ}`, and the loss weights `QWENMIND_W_{KL,CE,INTENT,CONF,EFFORT}`
  (1.0 / 0.5 / 0.1 / 0.1 / 0.1).

## 4. Ops
- Health (read-only): `curl -s localhost:8001/healthz` →
  `{"ok":true,"uptime_s":…,"requests_logged":…,"upstream":
  "http://127.0.0.1:8000/v1","upstream_ok":true}`.
- Logs: `tail -f logs/tap.log` (supervisor banners + tap stderr).
- Traffic stats: `python -m store.stats --last 200`; raw browsing via
  the one-liners in NOTES.md "The record format".
- Stop (bracket trick so pkill doesn't match the killing shell):
  `pkill -f 'tap[.]server'` (the supervisor respawns it in 2 s!), then
  `pkill -f 'tap[.]run'` for the supervisor itself.
- Restart recipe (NOTES.md "Ops"):
  `setsid nohup bash tap/run.sh </dev/null >/dev/null 2>&1 &`, then
  `curl -s localhost:8001/healthz`.

## 5. Open issues
1. **No per-request auth** — the loopback-only bind is the mitigation;
   do NOT widen the bind (HARD ground rule).
2. **Record size ~1 MB/exchange at top-k=20** — system prompt +
   per-token top-20 logprobs; a heavy day is several GB. The 30-day
   retention auto-prunes; `QWENMIND_TOP_K` and
   `QWENMIND_RETENTION_DAYS` are the tuning knobs (lower k = smaller
   files, weaker signal).
3. **No client identity** — the tap cannot distinguish OpenCode's own
   traffic from other local clients hitting :8001; none are expected
   (loopback; OpenCode is the only configured client). The `session`
   field would pick up any `*session*` request header — currently none
   is sent, so it is null.
