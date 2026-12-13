# MindTwin — Methodology: mirroring Qwen's next-token distributions from random init

One-page reference for the twin model + trainer + held-out scorecard (built
2026-11-13; first real-traffic training 2026-11-16; first held-out scorecard
2026-11-16). Source of truth: **`twin/model.py`** (architecture),
**`twin/train.py`** (loss + protocol), **`twin/evaluate.py`** (held-out
scorecard), **`store/replay.py`** (training-data construction).

| | |
|---|---|
| **Purpose** | Mirror the running Qwen3.8-27B's next-token distributions (the per-token top-20 logprobs captured by the tap) plus its latent readouts (intent / confidence / effort) — from a random init, as the experiment. |
| **Inputs** | The tap's JSONL (`data/tap_*.jsonl`) via `store/replay.py` → sequences of (context, per-position top-k targets + sampled token ids, intent/conf/effort labels). |
| **Output** | `twin/ckpt/latest.pt` (weights + optimizer + step, ~2.13 GB, NOT versioned) + `offsets.json` (online tail position); monitor/query readouts on demand. |

## 1. Architecture (177.6 M params — random init by design)
- Causal transformer: d=512, L=12, heads=8, RoPE (base 10000, max_seq
  16384), pre-LayerNorm, SwiGLU FFN at 4× d, fused QKV,
  `scaled_dot_product_attention`, additive causal + left-pad mask.
- Weight-tied embedding/head: the output projection reuses the input
  embedding — this is how a 248320-vocab model stays at ~178 M.
- Vocab: 248320 from the model config (`text_config.vocab_size`), NOT
  `tokenizer.vocab_size` (248044) — AGENTS.md pitfall 3; resolved by
  `store/replay.py::model_vocab_size`.
- Readout heads on the FINAL hidden state: intent 4-way
  (answer/tool/clarify/refuse), confidence 1, effort 1 (label =
  log1p of the reasoning-token count). The conf/effort heads are tamed
  at init (small uniform weights, zero bias) so their MSE doesn't
  explode at step 0.
- **Random init is the experiment** — no pretrained weights; the twin
  must learn Qwen's behavior from the tapped stream.
- Size is tunable via `QWENMIND_TWIN_{D,LAYERS,HEADS}` env vars — but
  that is an architecture change: `cp twin/ckpt/latest.pt` first, then
  delete and retrain (checkpoints are not versioned).

## 2. Training-data construction (`store/replay.py`)
- **Chat template verbatim**: each record's messages are rendered with
  the exact Qwen3 chat template (`apply_chat_template(...,
  add_generation_prompt=True, tokenize=True)`, tools included) so the
  twin sees exactly the tokens Qwen saw. Template quirks: flat
  BatchEncoding `input_ids`; "Reasoning effort is set to xhigh…"
  injected into system messages (AGENTS.md pitfalls 2 and 4).
- **Token-text → id re-encoding**: the API returns token TEXT, not ids;
  generated tokens are re-encoded with the Qwen tokenizer to recover
  ids. A token that re-encodes to >1 id drops that position from the
  targets (logged as `aligned=x/y`).
- **`normalize_messages()` — why it exists (the 2026-11-16 incident)**:
  OpenAI records carry assistant `tool_calls[*].function.arguments` as
  a JSON *string*; the Qwen3 chat template runs
  `tool_call.arguments|items` and expects a *mapping*. vLLM parses the
  string before templating live requests, so the engine never sees the
  mismatch — raw replay raised `TypeError: Can only get item pairs from
  a mapping` and `seq_from_record`'s bare except silently dropped the
  record. 15 of 17 real user records — every record with an assistant
  tool_calls turn, i.e. essentially every multi-turn OpenCode session —
  were affected. `normalize_messages()` deepcopies the messages and
  `json.loads` each arguments string into a dict (unparseable → `{}`,
  which the template renders as a tool call with no parameters); after
  the fix, 4/4 (11-13) and 21/22 (11-16) records are usable.
- **Windowing**: targets are windowed to the LAST `max_targets` tokens
  (default 2048 — the most recent generation, contiguous with the
  left-truncated context) and the context is left-truncated to
  `max_ctx` (4096) minus the target count. If n_ctx ≤ 0 the sequence is
  dropped — the 2026-11-16 context-budget fix (`input_ids[-0:]`
  previously kept the WHOLE context when max_targets==max_ctx).
- **Label heuristics** (`_intent_label` and friends): intent —
  tool_calls present → `tool`; refusal-phrase match on the first 240
  chars of the answer → `refuse`; a short stop-finished answer ending in
  "?" → `clarify`; else `answer`. Confidence — mean `exp(lp)` over the
  generated tokens (0.5 if absent). Effort — `log1p(#reasoning tokens)`.

## 3. Loss (verbatim; weights from `tap/config.py`)

```
total = 1.0·KL(twin ‖ Qwen top-20) + 0.5·CE(sampled token)
      + 0.1·intent CE + 0.1·conf MSE + 0.1·effort MSE
```

- **The stable other-bucket KL** — only the observed top-k (≤ 20) of
  Qwen's distribution is captured, so the implied full distribution is
  reconstructed as: q = Qwen's mass renormalized over the observed top-k
  (`q_j = exp(lp_j) / (1 − m_out)`); `m_out = 1 − Σexp(lp_j)` clamped to
  `[0, 1−1e-6]` — the "other" bucket. The twin's mass on that complement
  is computed stably as `log p_other = log(1 − Z_topk/Z) =
  log1p(−exp(lse_t − lse_all))` (lse_t = logsumexp over the observed
  top-k logits, lse_all over all logits); the naive
  `1 − sum(exp(topk))` was numerically unstable (build-day fix #7). The
  KL is chunked at 128 positions to bound the (n, V) intermediates;
  top-1 agreement is tracked per chunk under `no_grad`.
- CE is against the token Qwen actually sampled (the captured id).

## 4. Training protocol
- **Online** (`--online`, the live daemon): polls the last two daily tap
  files every 2 s; trains when records are buffered and ≥ 10 s have
  passed since the last step.
  - **Drain semantics (2026-11-16, both fixes)**: binary read from the
    last byte offset; consumes COMPLETE lines only — the read chunk is
    truncated at its last newline, so a trailing chunk without its
    final newline (the record the tap is still writing) is left for
    the next poll and retried until its newline lands; offsets are
    BYTES (files carry multibyte UTF-8; char-count offsets would
    drift); complete-but-corrupt lines are skipped AND logged
    ("[online] skipped N unparseable line(s)"). The stored offset is
    EXACTLY the end of the last consumed complete line — the trailing
    empty `split(b"\n")` element is NOT counted (counting it was the
    phantom byte, see tracker.md 2026-11-16 "Drain offset bugs") — so
    it never exceeds the file size and never lands mid-record; a
    drain with no new complete lines is a pure no-op, and the
    `size < start → start = 0` rollback only fires on true
    truncation/rotation. The first 2026-11-16 drain fix only made the
    READ consume complete lines; its offset arithmetic still
    overshoot by one byte per drain, which caused the mid-record
    starts (first record of each append batch lost its `{`), the
    phantom `size < start` rollbacks, and whole-file re-drains with
    duplicate training during idle gaps.
  - **Resume**: `twin/ckpt/offsets.json` (per-file byte offsets) +
    `latest.pt` (weights + optimizer + step). Restarting is safe.
    Fresh start (no offsets.json): every existing tap file is trained
    from byte 0 — the whole tail-window archive is learned once
    (the 2026-11-16 08:09 restart did exactly this; before the fix,
    a fresh start began at the current EOF, silently skipping the
    pre-restart archive — so the 06:48 restart did NOT re-learn the
    previously-dropped records, contrary to its stated intent).
  - **Save cadence**: every 25 steps or 5 min, whichever first →
    `latest.pt` (~2.13 GB, NOT versioned — cp it before architecture
    changes).
  - **Device**: `select_device` picks cuda only if free VRAM > 5 GB at
    startup, else CPU fallback; bf16 autocast on cuda.
- **Offline** (`--offline --data data --steps N`): replays the files in
  passes of up to 32 sequences, saving after each pass — for burning in
  compute on captured history.
- **Optimizer**: AdamW, lr 3e-4, weight decay 0.01, grad clip 1.0. One
  sequence per optimizer step; a "batch" is a buffer of sequences
  trained sequentially (the log's `aligned=x/y` counts them).

## 5. Current results (2026-11-16 — honest numbers)
- Step 22 by 06:56 UTC (step 15 pre-restart; trainer restarted 06:48 to
  pick up the code fixes); step 66 at the doc-set commit (~07:33), still
  chewing the 117-sequence backlog batch from the first drain.
- KL: ~12.6 (build day) → ~10.3–11.0 (steps 17–22) → 8.1–9.5
  (steps 23–29) → ~6.5–6.9 (steps 65–66).
- top1_agree: ~1–7% (0.8–4.3% on steps 17–22; up to 6.9% by step 24;
  build day ~3–8%). A uniform distribution over 248320 would give ~0% —
  1–7% is real but early signal.
- Intent head: already classifying the right label on real records
  (intent loss ~0.06–0.11 at steps 22–29). Conf/effort heads: tamed at
  init (conf MSE ~1e-3–1e-2; effort MSE swings 0.003–12 on the
  high-reasoning backlog batch — still settling).
- Step timing: 5–50 s typical; 170.6 s (step 16), 173.7 s (step 23) and
  176.6 s (step 65) where the user's live exchange saturated vLLM at the
  same time (GPU contention — the free slice shrinks to ~3–5 GB while
  serving).
- **Expectation**: days of real traffic are needed before the twin is
  genuinely useful; monitor + logs are useful from day one
  (`python -m twin.monitor --last 20 --twin`,
  `python -m twin.query "..."`).

## 6. Evaluation (held-out scorecard)

`twin/evaluate.py` — a CLI held-out scorecard, **INFERENCE ONLY**
(`torch.no_grad`), **CPU by default** (the GPU is shared with vLLM live
traffic and the online trainer; `--device cuda` is allowed but prints a loud
warning first). It scores the checkpoint on tap traffic the online trainer has
**not consumed yet**, reusing the real `store/replay.py::seq_from_record`
(normalize_messages + identical windowing) and the EXACT
`train.py::sequence_loss` math, so the numbers compare directly to the train
log.

**Held-out definition (the subtle part).** MindTwin trains *online* from byte
0, so "the rest of the file" is not held out — the trainer consumes it. The
clean split is the byte frontier in `twin/ckpt/offsets.json`, which is
EXACTLY the end of the last complete line the trainer has drained.
`--since-offset` scores the records that *start at/after* that offset (the
true held-out tail). `--offset BYTES` overrides the frontier; with no flag it
scores the whole file (archive / in-sample baseline). If the tail holds <5
records it falls back to the last N whole records and flags that they may be
in-sample.

Run it:
```
python -m twin.evaluate --since-offset        # held-out tail (the point)
python -m twin.evaluate                       # whole file (archive baseline)
python -m twin.evaluate --records 10 --max-targets 512 --device cpu
python -m twin.evaluate --selftest            # verify the loss port, then exit
```

**Metric definitions.**
- `top1_agree` — twin's full-vocab argmax == Qwen's **sampled** token
  (the trainer's exact `sequence_loss` definition), per position, averaged
  over positions. This is the train log's `top1_agree`, so it is directly
  comparable. (The spec's "Qwen top-1" — argmax over the captured top-20 by
  max lp — is reported separately as `top1_agree_vs_topk`; it differs only by
  the fraction of positions where Qwen's sampled token ≠ its own top-1.)
- `top1_agree_obvious` / `top1_agree_branchy` — the same sampled-token
  agreement split by Qwen's certainty at the position (top-20 argmax lp):
  *obvious* = lp ≥ −0.69 (p ≥ 0.5), *branchy* = the rest; position counts are
  reported.
- `kl`, `ce` — the EXACT `train.py::sequence_loss` KL (twin ‖ Qwen top-20,
  stable other-bucket) and CE (vs sampled token), averaged over positions.
  Same ruler as the train log. (The KL/CE/top-1 code in `evaluate.py` is a
  **verbatim port** of `sequence_loss` — keep the two in sync; `--selftest`
  re-checks parity. Note the trainer runs bf16 autocast on the GPU while the
  CPU scorecard runs fp32, so tiny numerical differences vs the train log are
  expected.)
- `baseline_top1` — the most-frequent sampled target token in the scored file
  (the "always predict the mode" model). Reports (a) the fraction of positions
  where **Qwen's** top-1 == that token (the trivial model's score) and (b)
  where the **twin's** top-1 == it. The headline "vs baseline" line is
  `twin top1_agree − baseline_top1_qwen`: to have learned anything, the twin
  must beat (a).
- Readouts (per record, final hidden state, as in training): `intent_acc`
  (twin label == replay.py heuristic), `conf` (Pearson corr + MAE vs the mean
  exp(lp) label), `effort` (Pearson corr vs the log1p(reasoning tokens)
  label).
- One row per run is appended to `data/eval_scores.csv` (the sanctioned
  data/ write; data/ is gitignored).

**First held-out scorecard (2026-11-16 ~11:20 UTC, checkpoint step 247).**
Tail = 25 records (11:01–11:08) at/after offset 274,945,262; 19,422 positions:

| metric | value |
|---|---|
| top1_agree (twin argmax == sampled) | **4.31%** |
|   obvious (n=16,650) / branchy (n=2,772) | 4.25% / 4.69% |
|   vs Qwen top-20 argmax (secondary) | 4.58% |
| KL (nats) | 7.666 |
| CE (nats) | 7.658 |
| baseline_top1: mode token `.` — Qwen top-1 == it / twin top-1 == it | 2.74% / 0.00% |
| **vs baseline** (twin top1_agree − baseline_top1_qwen) | **+1.57 pts** |
| intent_acc | 100% (25/25 — degenerate: all 'tool') |
| conf: corr / MAE | −0.06 / 0.072 |
| effort corr | +0.31 |

**Honest reading.** The concurrent in-sample train log (steps 238–251) ran
KL 6.2–7.6 and top1_agree 2.7–10.3%; the held-out tail (KL 7.67, top1_agree
4.31%) sits *inside* that range. The reason is that **all 25 tail records
predate the checkpoint save (11:14:37)**: the tail is *reader-level* held-out
(the offset frontier had not passed them) but is likely partially in-sample at
the *weight* level, so the small in-sample→held-out gap is **not yet a clean
memorization measure**. A future run whose checkpoint clearly trails the
offset frontier will give the true held-out gap. What the numbers do support:
the twin **beats the trivial mode-predictor baseline by +1.57 pts** and never
degenerates to the mode (twin top-1 == `.` on 0.00% of positions vs Qwen's
2.74%); effort is weakly correlated (0.31) while confidence is uncalibrated
(corr ≈ 0); and the 100% intent accuracy is on a degenerate all-'tool' tail,
so it is not evidence of multi-class intent learning.

## 7. Open issues
1. **Tail-window approximation**: windowing to the last 2048 targets
   drops the earlier generated prefix from the targets — a 3,957-token
   generation only trains on its last 2,048 tokens (the context ends
   where the window begins, so the boundary is contiguous, but the
   early positions of long generations are never supervised).
2. **Checkpoint not versioned**: only `latest.pt`, no run history.
   Convention: `cp latest.pt` before architecture changes / big
   experiments (AGENTS.md ground rule).
3. **Alignment loss for multi-id token decodes**: tokens that re-encode
   to >1 id are dropped from that position's targets/top-k with no
   loss or sub-token decomposition; `aligned=x/y` in the train log
   quantifies how often it happens.
4. **`monitor --twin` loads the ~2 GB checkpoint on every run** — slow
   on a VRAM-tight box; fine for occasional use.
5. **`evaluate.py` carries a verbatim port of the loss math** — the
   KL/CE/top-1 code is copied from `twin/train.py::sequence_loss` (it cannot
   be imported, which only returns the aggregate). If `sequence_loss`
   changes, the port must be re-synced; `python -m twin.evaluate --selftest`
   re-checks parity on one record. (The selftest surfaced a
   `torch.nullcontext` CPU-path bug in `train.py` — fixed 2026-11-16
   with `contextlib.nullcontext()`; effective from the next trainer
   restart.)
6. **Checkpoint lags the offset frontier** — `latest.pt` is saved
   periodically (every 25 steps / 5 min) and trails the `offsets.json`
   read pointer, and the online trainer re-drains archive records, so the
   "reader-level held-out" tail can be partially in-sample at the weight
   level. A clean held-out run needs a checkpoint that clearly trails the
   frontier (i.e. score soon after a checkpoint save, or pin `--offset` to
   the frontier recorded in the checkpoint's save window).
