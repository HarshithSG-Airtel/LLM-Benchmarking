# qwen_mind — Project Tracker

## Directory layout
```
tap/         server.py (passthrough proxy, 127.0.0.1:8001 → vLLM :8000), logger.py
             (daily JSONL, 30-day lazy prune), config.py (QWENMIND_* env vars +
             loss weights), run.sh (supervisor: auto-restart loop)
store/       replay.py (JSONL → training sequences: chat template,
             normalize_messages, token re-encoding, windowing), stats.py
twin/        model.py (MindTwin 177.6M), train.py (--online / --offline),
             monitor.py, query.py, ckpt/ (latest.pt ~2.13 GB + offsets.json —
             NOT versioned)
data/        tap_YYYY-MM-DD.jsonl (raw captures), monitor_YYYYMMDD.jsonl
logs/        tap.log, train.log, train_online.log
capture/     Phase 2 activation-capture stubs (deferred 2026-11-13: live-only,
             no vLLM pause on the single-GPU box)
probes/      Phase 2 probe stubs (deferred)
docs/        tracker.md, tap_methodology.md, twin_methodology.md
```
Python env for everything: `/mnt/tmp/B0336827/LLM-Benchmarking/venv_all/bin/python`.
`data/`, `logs/`, `twin/ckpt/` are gitignored (`qwen_mind/.gitignore`).

## Status
- [x] Tap running — pid 736267 (2026-11-16, ~64 h uptime), `upstream_ok=true`,
      requests_logged growing
- [x] Real traffic flowing — first captured after the user's full OpenCode
      restart, 2026-11-16 ~06:34 UTC
- [x] tool_calls template fix verified — `store/replay.py::normalize_messages()`;
      4/4 (11-13) + 21/22 (11-16) records usable
- [x] Online-drain race + context-budget guard fixed — `twin/train.py`
      (complete-lines-only drain, byte-accurate offsets)
- [ ] Twin learning — step ~2,367 at the 2026-12-03 check; over ~2 weeks
      KL 12.6 → ~4–6, top1_agree ~1% → ~13–22%; still early — held-out
      scorecard + what-to-expect curve: docs/evaluation_plan.md
      (online trainer stopped 2026-12-03 ~01:35 to free VRAM; resume with
      the restart recipe in the 2026-12-03 Current section)
- [ ] Checkpoint backup convention — adopted (`cp latest.pt` before any
      architecture change); no backup taken yet
- [ ] Phase 2 (activation capture + probes) — deferred by owner 2026-11-13

### Current (2026-11-16): real traffic + the tool_calls template fix

**Why the tap had zero captures for 3 days (06:31 check).** Root cause:
OpenCode reads its config at process start — every session in the running
instance predated the 2026-11-13 config switch and went direct to :8000.
The user fully restarted OpenCode; real traffic started flowing ~06:34
UTC. (The 06:31:02 record is a synthetic tap-verification probe: one user
message, `max_tokens=60`, 58 tokens.)

**First real records.** 06:36:30 — 7 messages, 17,284-char system prompt,
13 tools; a 3,957-token answer with 2,058 reasoning tokens (52%) ending in
a tool call (e2e 78.6 s, 51.2 tok/s, ttft 3.68 s). Aborted/error attempts
are logged too, by design: the 06:34:48 record is a vLLM upstream error
("Unexpected reasoning effort high. Supported types are xhigh (default),
medium, and low.") with 0 tokens. Later exchanges: 6,131 and 6,514
tokens, tool-call-dominated; more large ones all day (9,874, 7,186,
6,241, 5,583…). Tap file grows ~1 MB per exchange at top-k=20 (system
prompt + per-token top-20 logprobs) — a heavy day can be several GB; the
30-day auto-prune applies.

**INCIDENT (found while writing docs): 15 of 17 real user records were
silently UNUSABLE for training.** `apply_chat_template` raised
`TypeError: Can only get item pairs from a mapping`: the Qwen3 chat
template runs `tool_call.arguments|items` (expects a MAPPING); OpenAI
records carry assistant tool_calls arguments as a JSON STRING; and vLLM
parses the string before templating live requests — raw replay does not.
Every record containing an assistant tool_calls turn (i.e. essentially
every multi-turn OpenCode session) was dropped by `seq_from_record`'s
bare except.

**FIX (store/replay.py, verified): `normalize_messages()`** — deepcopy
the messages, `json.loads` each tool_call.arguments string into a dict
(unparseable → `{}`). After the fix: 4/4 (2026-11-13) and 21/22
(2026-11-16) records usable — the one unusable is the 0-token error
record, by design.

**ALSO FIXED (twin/train.py, same session):**
- (a) **Online drain race** — old code read to stat-size,
  `JSONDecodeError`'d on a partial line, then advanced the offset past
  it (record lost forever; a live ~1 MB write is not atomic). New drain:
  binary read, consumes COMPLETE lines only (a trailing chunk without
  its final newline is left for the next poll), byte-accurate offsets
  (files carry multibyte UTF-8; char-count offsets would drift),
  complete-but-corrupt lines are skipped AND logged ("[online] skipped
  N unparseable line(s)").
- (b) **Context-budget guard** — with max_targets=4096=max_ctx, n_ctx=0
  and `input_ids[-0:]` kept the WHOLE context, silently breaking the
  budget. Now targets are windowed to the LAST max_targets tokens
  (contiguous with the left-truncated context) and n_ctx≤0 returns
  None.
- (c) `--max-targets` default 4096 → 2048.

**Trainer restart 06:48 UTC.** Old pid 737019 (pre-fix code in memory,
running since 2026-11-13) stopped; `offsets.json` deleted so the
previously-dropped records get re-learned; new pid 1522273 resumed from
`latest.pt` at step 15 (weights intact, nothing lost) and re-drained both
files from byte 0.

**Skipped-line note.** One unparseable line was skipped + logged during
the first drain (06:52:52 — transient mid-write artifact). A later
full-file scan of both JSONL files: every line on disk parses — no data
lost.

**Step 16 (first real record trained, ctx=2048 tgt=2048): 170.6 s** — GPU
contention: vLLM serving the user's live session holds ~86–92/96 GB, the
free slice is volatile (~5.4 GB free at the time; ~3 GB at the
documentation check ~07:05). Steps 17–22 ran in 10–47 s (KL ~10.3–11.0,
top1_agree 0.8–4%) on the backlog batch of 117 sequences
(`aligned=117/117` in the log — the trainer was still chewing that batch
at the ~07:33 doc commit, step 66, KL ~6.5–6.9).

**Live stats.**
- 06:56 UTC: tap pid 736267 (uptime ~64 h, requests_logged=42,
  upstream_ok=true); 44 records on disk (4 from 11-13 + 40 from 11-16,
  tap_2026-11-16.jsonl ≈ 40 MB); trainer pid 1522273 at step 22;
  checkpoint latest.pt 2.13 GB.
- Re-verified while writing the doc set (~07:02–07:35): requests_logged
  52→64; tap_2026-11-16.jsonl 50→62 records (54→66 total on disk,
  ≈ 51→90 MB and growing — records swell in long sessions, since each
  request carries the full conversation history; the file includes this
  documentation session's own traffic); trainer steps 23–66 (KL
  9.1→6.5, top1_agree up to 6.9%); GPU free ~3 GB.

**Drain offset bugs (found ~07:45, fixed same day; trainer restarted
08:09 UTC).** The morning's "ALSO FIXED (a) Online drain race" fix
removed the partial-line loss but the drain's OFFSET ARITHMETRIC was
still wrong — four compounding bugs in `run_online`/`drain`:
1. **Phantom byte** — the consumed chunk ends with `b"\n"`, so
   `stable.split(b"\n")` yields a trailing EMPTY element; the loop
   counted it as `len(b"")+1` and stored an offset 1 byte PAST the
   true tail of the last complete line (confirmed on the live file:
   stored 34807649 vs true end 34807648).
2. **First-byte loss** — the next drain started at that overshoot
   position, i.e. mid-record, so the FIRST record of each append
   batch was read without its `{`, failed JSON parse, and was counted
   in "skipped unparseable line(s)" (later records in the batch
   parsed fine). The phantom also appeared on empty chunks (offset
   drifted +1 per idle drain, landing mid-record).
3. **Full-file re-read / duplicate training** — the stored offset
   exceeded the file size, so every drain that ran while the file had
   not grown fired `size < start → start = 0` and re-drained the
   ENTIRE file into the buffer. No drain runs while a training step
   executes (steps take 10–170 s), so whole-file re-reads
   accumulated during idle gaps: this is the **117/117 mystery** —
   step lines since the 06:48 restart show `(aligned=117/117)` even
   though the file held ~63–68 records; the "batch" was a pile of
   duplicate whole-file re-drains, and each record got trained
   multiple times.
4. **Fresh-start-at-EOF (design)** — at startup, `run_online`
   initialized offsets from `p.stat().st_size` ("start at current
   EOF") when `offsets.json` was missing. Consequence: the 06:48
   restart (offsets.json deleted to "re-learn the previously-dropped
   records") did NOT re-train ANY pre-restart record — the archive
   was skipped entirely, contrary to what was stated at the time
   (the "re-drained both files from byte 0" line above describes the
   intent, not what that code did; and `tap_2026-11-13.jsonl` — 4
   records — is 3 days old and outside the tailer's 2-day window
   `_taped_files()` anyway, so the online trainer never reads it).

**Fix (twin/train.py, verified):** (i) `drain()` now iterates
`stable.split(b"\n")[:-1]` — the trailing empty element is dropped —
so the stored offset is EXACTLY the end of the last consumed
complete line (`start + len(stable)`): never past the file size,
never mid-record; a no-append drain is a pure no-op, and a pending
partial line is retried on the next poll and consumed exactly once
when its newline lands. The `size < start → start = 0` guard is kept
for true truncation/rotation only. (ii) Fresh start (no
offsets.json) now begins every existing tap file at byte 0, so the
whole tail-window archive is trained once — this 08:09 restart is
what finally (re)trains the previously-skipped 11-16 archive
(including the tool_calls records the 06:48 restart was supposed to
re-learn).

**Verification.** Throwaway harness (`/var/tmp/opencode/test_drain.py`,
not in the repo) drives the REAL `run_online`/`drain` via
monkeypatched `_taped_files`/config-dirs/`log`/`build_sequences`/
`time.sleep` against a temp tap file, appending records between
drains (incl. multibyte UTF-8 lines and a partial line completed
between polls): OLD code 8/8 checks PASS confirming all four bugs
(offset = size+1 after every consuming drain; first record of an
append batch skipped; whole-file re-drain on every idle drain — an
archive record trained 3×; fresh-start trained nothing; offset
mid-record after a partial write). NEW code 10/10 PASS: offset
always == end of last complete line (≤ size at every checkpoint),
each of 9 records trained exactly once in order, zero parse skips,
pending partial line unconsumed while incomplete then consumed
exactly once. Live restart 08:09 (pid 1522273 → 1673425;
`[ckpt] resumed step=112` from latest.pt — weights intact, only the
data reading restarted): first drain pulled the whole
`tap_2026-11-16.jsonl` archive (71 records at the time, 158.6 MB) →
first step line `(aligned=71/71)` — a real archive batch, not
117-with-duplicates; by 08:17 steps 113–122 all `aligned=71/71`,
ZERO "skipped unparseable line(s)" lines since restart, and
offsets.json (158556486) ≤ live file size (172367098) at every
check.

**Storage cleanup (user-approved, executed ~08:30 UTC).** `sudo rm -rf
/home/ml/.cache/uv` (ml's uv wheel cache; user approved after the
safety case: pure download cache, no uv processes running, installed
envs do not read from it, cache untouched since Sept 7). Result: root
`/dev/nvme0n1p1` 447G/492G (95%) → 423G (90%); free 26G → 49G — ~24 GB
actually freed vs the 56 GB du estimate in
`docs/storage_report_2026-11-16.md` (gap presumed du-vs-df block
accounting plus cache entries hardlinked into installed envs — in use,
correctly left intact). Remaining safe items still awaiting approval:
pip cache ~12 GB, journal vacuum ~3.4 GB, apt cache + stray CUDA .deb
~5 GB (≈20 GB more, would take / to ~85%).

**First held-out scorecard (~11:20 UTC).** Built `twin/evaluate.py`
(inference-only scorecard, CPU by default; reuses `store/replay.py`
sequence-building + the exact `train.py::sequence_loss` math) and ran it on
the held-out tail — records at/after the offsets.json frontier
274,945,262: **25 records (11:01–11:08), 19,422 positions, checkpoint step
247**. Numbers: **top1_agree 4.31%** (obvious 4.25% / branchy 4.69%; vs Qwen
top-20 argmax 4.58%), **KL 7.666**, CE 7.658, intent_acc 100% (degenerate:
all 25 are 'tool'), conf corr −0.06 / MAE 0.072, effort corr +0.31.
**vs baseline:** twin top1_agree (4.31%) − baseline_top1_qwen (2.74% = the
"always predict the mode token `.`" model) = **+1.57 pts** — the twin beats
the trivial mode predictor and never degenerates to the mode (twin top-1 ==
`.` on 0.00% of positions vs Qwen's 2.74%). **In-sample gap note:** the
concurrent train log (steps 238–251) ran KL 6.2–7.6 / top1_agree 2.7–10.3%;
the held-out tail sits *inside* that range because all 25 records predate the
checkpoint save (11:14:37) — so the tail is reader-level held-out (the offset
frontier had not passed them) but likely partially in-sample at the weight
level, and the gap is **not yet** a clean memorization measure (a future run
with a checkpoint trailing the frontier will give the real held-out gap). One
row logged to `data/eval_scores.csv`; full method + metric definitions:
`docs/twin_methodology.md` §6 "Evaluation".

**CPU-path landmine in train.py (found by the evaluate builder ~11:20,
fixed same day).** `sequence_loss` referenced `torch.nullcontext()` —
no such API in torch 2.13. The live trainer never hits it (always CUDA,
`use_amp=True` branch), but any trainer START on CPU (the <5 GB-free
auto-fallback, plausible on this box during live-session GPU peaks)
would crash at the first step. One-line fix: `contextlib.nullcontext()`
+ import. Live trainer (pid 1673425) unaffected; the fix takes effect
at the next restart.

### Current (2026-12-03): status check; evaluation design persisted
- **Status check (2026-12-03):** tap pid 736267, uptime ~19 days,
  requests_logged=2260, upstream_ok=true; trainer pid 1673425, step
  ~2,367 (KL ~4.2–5.8, top1_agree ~13–22% — up from ~1–7% at step 22 on
  11-16); capture data through tap_2026-12-02.jsonl (360 MB; the 12-03
  file had not started at check time); root FS crept back to 92%
  (431G/492G, 42G free) — ~8 GB of journal/syslog/cache growth since the
  11-16 cleanup; the pending ~20 GB cleanup is still unapproved.
- **Online trainer STOPPED 2026-12-03 ~01:35** (user request: free VRAM;
  vLLM untouched per ground rules). Verified nothing broke: the last step
  was 2367 at 2026-12-02 17:00:41 — for the ~8.5 h before the kill the
  trainer only polled an idle tap (no new captures since 12-02 17:00) and
  was NOT mid-step. SIGTERM does not trigger the `KeyboardInterrupt`
  clean-save path, so no final checkpoint was written: `latest.pt` stays
  at the 12-02 16:58 save (step ~2360); steps 2361–2367 are consumed
  (offsets.json is past them) but unsaved — ~7 of 2,367 steps not
  re-trained on restart, negligible. `offsets.json` verified intact
  (valid JSON, every offset ≤ file size, live 12-03 file at 98,219 of
  ~10 MB — new data since the stop will be picked up on resume). Tap and
  vLLM both healthy afterwards (healthz ok, upstream_ok=true, vLLM
  /health OK, 82.9/97.9 GB). Restart: `setsid nohup $PY -m twin.train
  --online </dev/null >> logs/train_online.log 2>&1 &` — resumes from
  latest.pt + offsets.json.
- **Experiment design persisted** to `docs/evaluation_plan.md`: the
  6-item test menu, the what-to-expect curve (boilerplate first, branchy
  later, conf last; a flat curve after ~a week of real traffic is a
  legitimate negative result), the readout analysis (conf is the only
  genuine inference head — Qwen's probabilities are not in the text;
  intent/effort are read-offs under the current final-hidden-state
  design), the pre-generation-readout design option, and the open
  decisions. Until this write-up the design existed only in the
  2026-11-16 conversation.

### 2026-11-13: build day
- Full build + end-to-end verification (streaming, non-streaming, real
  tool calls, multi-turn with tool history, abort logging). 4 test
  exchanges captured (437 tokens, 55% reasoning, 1 tool call).
- OpenCode config switched: default provider `vllm-rocinante-tap`
  (baseURL http://127.0.0.1:8001/v1) in `~/.config/opencode/opencode.json`;
  the original direct provider `vllm-rocinante` kept as a one-line
  fallback.
- Tap + supervisor + online trainer running; twin at step ~14 by end of
  day: KL 12.6 → 9.9, top-1 agreement ~3–8%, intent head already
  classifying the right label on the test records.
- Bugs found and fixed during build (one-liners):
  1. `/v1/models` — double-open httpx client (leaked connection).
  2. vLLM emits `delta.reasoning`, not `delta.reasoning_content` (the tap
     accepts both names).
  3. `state["tokens"]` KeyError — never initialized before append.
  4. `Trainer.step` method shadowed by the `self.step` int counter.
  5. `apply_chat_template(tokenize=True)` returns a `BatchEncoding` with
     a FLAT `input_ids` list in this transformers version (both shapes
     handled in `store/replay.py`).
  6. Model true vocab is 248320 (model config `text_config.vocab_size`),
     NOT `tokenizer.vocab_size` = 248044 — template special tokens like
     `<|fim_prefix|>` = 248045 sit above the base vocab;
     `store/replay.py::model_vocab_size` resolves the truth.
  7. Top-k KL broadcast bug + numerically unstable complement term
     (rewritten as the stable other-bucket via
     `log1p(-exp(lse_t - lse_all))` — `docs/twin_methodology.md` §3).
  8. CE target needed to be a tensor (plain int list → crash).
  9. Nucleus sampling masked unsorted probs with sorted cutoffs (CUDA
     assert; rewritten with `scatter_` in `twin/query.py`).
  10. Checkpoint stored the wrong vocab (embedding shape mismatch on
      reload).
- Daemon lessons (carried into AGENTS.md ground rules + pitfalls):
  daemons MUST be launched `setsid nohup ... &` (bare nohup dies with
  the launching shell's process group — this bit the build session);
  pkill needs the bracket trick `pkill -f 'tap[.]server'` — and the
  killing command itself must not contain the plain target string, or it
  self-matches.

## Conventions
- One-page methodology docs in `docs/` (Purpose/Inputs/Output table +
  numbered sections + verbatim data/schema + findings with real numbers
  + open issues) — currently `tap_methodology.md` and
  `twin_methodology.md`.
- Tracker updated after any run/status change; critical numbers
  (losses, agreement rates, record counts, incident findings) persisted
  here as they happen — never left in conversation only.
- Orchestrator ruling 2026-11-16: the main session is the ORCHESTRATOR
  for quick answers only; any work > ~1 min of compute (training runs,
  re-scores, batch analysis over the tap logs) is delegated to a
  background subagent. Full wording: AGENTS.md
  "Orchestrator & delegation conventions (user ruling 2026-11-16)".
