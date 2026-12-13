# qwen_mind — Agent Briefing

## What this is
A live "thoughts-lab" on the locally-served `nvidia/Qwen3.8-27B-NVFP4` that
serves OpenCode. The worlds on one machine:
- **the tap** — a transparent OpenAI-compatible proxy between OpenCode and
  the vLLM engine (`tap/`). It sits at `127.0.0.1:8001`, forwards every
  request to `http://127.0.0.1:8000/v1` (SSE byte-faithful passthrough),
  injects `logprobs=true` + `top_logprobs=20`, and is fail-open (any tap-side
  error falls back to plain forwarding). Every exchange — prompt, completion,
  Qwen3's reasoning trace, and the per-token top-20 logprob distribution —
  lands as one JSON line in `data/tap_YYYY-MM-DD.jsonl` (30-day retention).
- **the twin (MindTwin)** — a 177.6M-param causal transformer built from
  random scratch (`twin/`): d=512, 12 layers, 8 heads, RoPE, SwiGLU,
  weight-tied embedding/head, vocab 248320, plus intent/confidence/effort
  readout heads. Trained online from the tap logs (or offline from the
  files) to mirror Qwen's next-token distributions and latent readouts.
- **the data** — `data/` (daily JSONL captures + monitor summaries),
  `twin/ckpt/` (weights + tail offsets), `logs/` (tap + training logs).

OpenCode is wired to the tap via `~/.config/opencode/opencode.json`: the
default model is provider `vllm-rocinante-tap` (baseURL
`http://127.0.0.1:8001/v1`); the original direct provider
`vllm-rocinante` (same engine, :8000) is kept as a one-line fallback.

## Read first (in this order)
1. `docs/tracker.md` — the project log: status, dated history, incidents,
   conventions. The top "### Current" section is the latest state.
2. `docs/tap_methodology.md` — one-page tap methodology: purpose/inputs/
   output, record schema verbatim, design decisions, ops, open issues.
3. `docs/twin_methodology.md` — one-page twin methodology: architecture,
   training-data construction, the loss (verbatim formula + the stable
   other-bucket KL), protocol, current results, open issues.
4. `docs/evaluation_plan.md` — the experiment design: test menu,
   what-to-expect curve, readout analysis, open decisions.
5. `NOTES.md` — the plain-language guide: what is saved where, the record
   format, how each piece works, change recipes, ops/restart, known quirks.
6. `README.md` — quickstart + layout.

## Directory map
- `tap/` — `server.py` (FastAPI passthrough proxy), `logger.py` (daily
  JSONL append, lazy 30-day prune), `config.py` (all knobs as `QWENMIND_*`
  env vars + the loss weights), `run.sh` (supervisor: restarts the tap in
  2 s if it ever dies)
- `store/` — `replay.py` (JSONL → training sequences: chat-template
  tokenization, `normalize_messages()`, token-text → id re-encoding, top-k
  packing, windowing), `stats.py` (quick human stats on captured traffic)
- `twin/` — `model.py` (MindTwin), `train.py` (`--online` tails the tap
  logs, `--offline` replays files), `monitor.py` (live "how is Qwen
  thinking" readouts), `query.py` (ask the twin; shows its latent
  readouts), `evaluate.py` (held-out scorecard; CPU-only; see
  twin_methodology § Evaluation), `ckpt/` (`latest.pt` + `offsets.json`
  — gitignored, NOT versioned)
- `data/` — `tap_YYYY-MM-DD.jsonl` (the raw captures — the treasure),
  `monitor_YYYYMMDD.jsonl` (append-only monitor summaries)
- `logs/` — `tap.log`, `train.log`, `train_online.log`
- `capture/`, `probes/` — Phase 2 activation-capture stubs (deferred; see
  their READMEs)
- `docs/` — `tracker.md`, `tap_methodology.md`, `twin_methodology.md`,
  `evaluation_plan.md`, `storage_report_2026-11-16.md`
- Python env for everything:
  `/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python` (torch 2.13,
  transformers 5.13.1, fastapi, uvicorn, httpx).

## Running state & daemons
Two daemons, both live, both launched `setsid nohup` (see HARD ground
rules; restart recipe below):
- **the tap** — `python -m tap.server` under the `tap/run.sh` supervisor
  (respawns in 2 s if it dies). Live pid 736267 as of 2026-11-16 (~64 h
  uptime). Health (read-only): `curl -s localhost:8001/healthz` →
  `{"ok":true,"uptime_s":...,"requests_logged":...,"upstream":
  "http://127.0.0.1:8000/v1","upstream_ok":true}`.
- **the online trainer** — `python -m twin.train --online`; tails the last
  two daily tap files, steps as new exchanges land, saves to
  `twin/ckpt/latest.pt` every 25 steps / 5 min. Live pid 1522273 as of
  2026-11-16. Progress (read-only):
  `grep '\[step' logs/train_online.log | tail`.
- **Sessions predate-config bypass the tap entirely** — OpenCode reads
  `opencode.json` at process start; every session in a running instance
  keeps talking direct to :8000 and is NOT captured. A full OpenCode
  restart is what makes traffic flow through the tap (this is why the tap
  had zero captures from 2026-11-13 → 2026-11-16 until the user restarted
  ~06:34 UTC).
- **Restart after reboot** (the two commands from NOTES.md "Ops"):
  ```bash
  cd /mnt/tmp/B0336827/LLM-Benchmarking/qwen_mind
  PY=/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python
  setsid nohup bash tap/run.sh </dev/null >/dev/null 2>&1 &
  sleep 2 && curl -s localhost:8001/healthz        # expect ok:true, upstream_ok:true
  setsid nohup $PY -m twin.train --online </dev/null >> logs/train_online.log 2>&1 &
  sleep 5 && tail -3 logs/train_online.log         # expect "[online] tailing tap logs"
  ```

## The vLLM on this box
- `nvidia/Qwen3.8-27B-NVFP4` served by vLLM at `http://127.0.0.1:8000`
  (96 GB GPU) — the tap's upstream AND the co-tenant for all other GPU
  work. **This session itself runs on that engine** (through the tap).
- The engine holds ~86–92/96 GB while serving the user's live session;
  the free slice for the twin is volatile (~5.4 GB free observed during a
  heavy live exchange; ~3 GB at a quieter moment). Treat it as a shared,
  volatile budget — never more than a modest part of it at a time.
- Consequence: a twin step that lands while a live exchange is in flight
  is slow — **170 s observed** (step 16, 2026-11-16); typically 5–50 s
  otherwise. Do not read slow steps as a fault.
- The trainer checks free VRAM at startup (`select_device` in
  `twin/train.py`) and auto-falls back to CPU below 5 GB free; it does not
  re-check mid-run.

## HARD ground rules
- NEVER pause, kill, or reconfigure the vLLM engine (port 8000) or
  anything GPU-related. It serves the user's live OpenCode session and
  this session. If VRAM looks short: STOP and tell the user.
- The tap binds `127.0.0.1` only — loopback. NEVER widen the bind (no
  0.0.0.0, no LAN exposure): it carries the raw capture of every prompt
  and has no per-request auth.
- Checkpoints are NOT versioned — only `twin/ckpt/latest.pt` (weights +
  optimizer + step, ~2.13 GB). `cp twin/ckpt/latest.pt <backup>.pt`
  BEFORE any architecture change or experiment that could overwrite it.
- Daemons MUST be launched `setsid nohup ... &` — a bare `nohup &` job
  dies when the launching shell's process group is cleaned up (this bit
  the build session).
- Stop daemons with the pkill bracket trick so the pattern doesn't match
  the killing shell itself: `pkill -f 'tap[.]server'`,
  `pkill -f 'twin[.]train'`, `pkill -f 'tap[.]run'` — and the killing
  command itself must not contain the plain target string
  (`pkill -f 'tap.server'` self-matches).

## Known pitfalls
1. **`delta.reasoning`, not `reasoning_content`** — this vLLM build emits
   the thinking stream under `reasoning`; the tap accepts both names.
2. **`apply_chat_template(tokenize=True)` returns a `BatchEncoding` with a
   FLAT `input_ids` list** in this transformers version (not a dict of
   batched lists). `store/replay.py` handles both shapes; don't
   "simplify" it.
3. **Vocab is 248320, not `tokenizer.vocab_size` (248044)** — chat-
   template special tokens (e.g. `<|fim_prefix|>` = 248045) sit above the
   base BPE vocab; the truth is `text_config.vocab_size` in the model
   config, resolved by `store/replay.py::model_vocab_size`. The smaller
   number causes out-of-range embedding crashes.
4. **The chat template injects "Reasoning effort is set to xhigh..." into
   every system message** — the same text the serving harness injects
   (we run on this model). It briefly looked like a self-leak; it is not.
   Replay uses the identical template, so the twin trains on exactly the
   tokens Qwen saw.
5. **Token ids come from re-encoding token text** — the API returns
   token strings, not ids. A token that re-encodes to >1 id is dropped
   from that position's top-k (alignment shows as `aligned=x/y` in the
   train log).
6. **`lp` values are natural log-probs of the full softmax** (they sum to
   ~1 across the vocab). The distillation loss reconstructs the full
   distribution from the observed top-k + the implied "rest" mass (see
   `sequence_loss` in `twin/train.py` and `docs/twin_methodology.md` §3).
7. **tool_calls arguments: string vs mapping (2026-11-16 incident)** —
   OpenAI records carry assistant `tool_calls[*].function.arguments` as a
   JSON *string*; the Qwen3 chat template runs `|items` over it and
   expects a *mapping*. vLLM parses the string before templating live
   requests, so the engine never sees the mismatch — raw replay raised
   `TypeError: Can only get item pairs from a mapping` and
   `seq_from_record`'s bare except silently dropped the record (15 of 17
   real user records; every record with an assistant tool_calls turn in
   its prompt, i.e. essentially every multi-turn OpenCode session).
   Fix: `store/replay.py::normalize_messages()` (deepcopy + `json.loads`
   each arguments string into a dict; unparseable → `{}`).
8. **A running trainer cannot see code edits** — Python loads
   `twin/train.py` / `store/replay.py` at process start. After fixing
   either file you must restart the trainer (bracket-trick pkill, then
   `setsid nohup` restart from the recipe above; it resumes from
   `latest.pt` + `offsets.json` — nothing lost).
9. **OpenCode sessions started before a config change bypass the tap
   entirely** — `opencode.json` is read at process start. A config
   switch only affects sessions started afterwards; a running instance
   keeps going direct to :8000 (and its traffic is not captured).
10. **Drain offset invariant** — the offset stored in
   `twin/ckpt/offsets.json` must never exceed the tap file's size, and
   the drain advances to the end of the last COMPLETE line only (the
   trailing empty `split(b"\n")` element is not counted — that phantom
   byte caused the 2026-11-16 offset bugs: mid-record starts,
   first-byte loss, and whole-file re-drains; see tracker.md).

## Housekeeping
- After any run/status change (new incident, fix, restart, notable
  numbers), update the matching section in `docs/tracker.md` so the next
  session starts from truth. Critical numbers are persisted there as they
  happen — never left in conversation only.
- Keep scratch/throwaway writes out of `data/` — the tap files are the
  source of truth, append-only while the tap is live.
- `data/`, `logs/`, `twin/ckpt/` are gitignored (`qwen_mind/.gitignore`);
  commit only code + docs.

## Orchestrator & delegation conventions (user ruling 2026-11-16)
- The main session is the ORCHESTRATOR: it stays available for quick
  answers. Any work that burns more than ~1 minute of compute — training
  runs, re-scores, batch analysis over the tap logs — is delegated to a
  background subagent, never run in the orchestrator's own shell.
- Inline work = quick answers only: a handful of read-only, sub-30 s
  status checks (process alive? tap healthz? row count? last train
  step?). The moment an answer starts GROWING — multi-step digging,
  recomputing, investigating why something looks off — stop and
  delegate. Litmus: if a "quick verify" would need a third command, it
  is no longer quick.
- Subagents start stateless — every brief MUST repeat the operating
  rules: no background shell jobs in the subagent session (they die with
  the session); never touch the vLLM engine or any GPU process; commit
  only the files the subagent touched.
- Critical numbers (losses, agreement rates, record counts, incident
  findings) are persisted to `docs/tracker.md` as they happen — never
  left in conversation only.
