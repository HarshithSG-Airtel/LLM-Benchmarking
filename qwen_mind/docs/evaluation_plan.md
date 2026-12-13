# qwen_mind — Evaluation Plan ("is it improving?" design)

One-page reference for the EXPERIMENT DESIGN: what we test, why, and what to
expect. Source of truth for the *procedure*: `twin/evaluate.py` +
`twin_methodology.md` §6. For the *design and expectations*: this file.
(2026-12-03 — persisted from the 2026-11-16 design discussion, which had
lived in conversation only.)

| | |
|---|---|
| **Purpose** | Answer the question this lab exists to answer: *is MindTwin getting better at predicting Qwen's next-token distributions on data it has never seen?* — and what the intent/conf/effort readout heads are actually measuring. |
| **Inputs** | `twin/ckpt/latest.pt` (weights + step), `twin/ckpt/offsets.json` (reader frontier), the tap files in `data/` (Qwen's top-20 + chosen-token logprobs = ground truth). |
| **Output** | One row per run in `data/eval_scores.csv` (the learning-curve log) + a printed table; key numbers persisted to `docs/tracker.md`. |

## §1 The question (and what we are NOT asking)

MindTwin is **not** trying to become Qwen (177M vs 27B params; one narrow
traffic pattern). It is a **cheap probe of Qwen's habits**: "when this
situation appears in an OpenCode session, Qwen tends to say X with
probability Y." The experiment asks: how well does the twin track Qwen on
*new* data, and do the latent readouts predict what a human would call
"thoughts"?

**Success (operational):** the twin becomes a CPU proxy whose predictions
and readouts track Qwen's thinking closely enough to be useful for
monitoring and analysis — evidenced by the scorecard curve.
**A flat curve after ~a week of real traffic is a legitimate negative
result** (this architecture can't capture it) — better to learn that in a
week of observation than a month of guessing.

**Held-out = time.** The capture is chronological, so the natural test set
is *later*: train on yesterday, score on today. (Today's unlearned tail is
a reader-level approximation — caveat in §5.)

## §2 The test menu

1. **Next-day scorecard** (the core number) — top-1 agreement % + top-20 KL
   on unseen data. **Built** (`twin/evaluate.py`; CPU-only; ~1 min per 25
   records).
2. **Lazy-baseline guard** — "always predict the most-frequent token." The
   twin must beat it or it has learned noise, not structure. **Built**
   (same pass).
3. **Where it agrees** — split positions by Qwen's own certainty:
   *obvious* (Qwen top-1 p ≥ 0.5) vs *branchy* (p < 0.5). **Built**.
4. **Readout tests** — intent accuracy; conf correlation + MAE; effort
   correlation. **Built**.
5. **Novel-prompt probe** (the ultimate test, later) — give the twin a
   prompt it has never seen and compare its top tokens to Qwen's live
   distribution (the tap captures both for free). *Not built — needs a
   few days of data first; see §6.*
6. **Learning-curve log** — each run appends one row to
   `data/eval_scores.csv`; "is it improving?" = last row vs this row.
   **Built.** Cadence (daily cron? on-demand?) is an open decision (§6).

## §3 What to expect as it improves (how to read the curve)

- **Boilerplate improves first** — punctuation, common phrasings,
  tool-call syntax (the "obvious" bucket). Expect it to climb within days.
- **Branchy tokens (where Qwen itself is uncertain) improve slowly** —
  that is the interesting half. If after 1–2 weeks only the obvious bucket
  has moved: "it's a boilerplate machine" — still a real, useful result.
  If the branchy bucket is moving: genuine distributional knowledge.
- **The readouts look sane before token agreement does** — predicting one
  number per record is far easier than matching a 248,320-token
  distribution.
- **Confidence is expected LAST** (why: §4).
- **In-sample vs held-out:** the trainer's step lines are
  "studying with the answers out"; the scorecard is the real exam. The gap
  between them is the memorization component; it should shrink as data
  accrues.

**First data point (2026-11-16, checkpoint step 247, 25 records /
19,422 positions):** top1_agree **4.31%** (baseline 2.74% → **+1.57 pts**;
the twin never degenerates to the mode token), **KL 7.67 nats** (inside the
concurrent in-sample range 6.2–7.6), obvious 4.25% / branchy 4.69% (no
meaningful difference yet — noise floor), conf corr **−0.06** (a coin
flip — as expected), effort corr **+0.31** (weak but real), intent 100%
(degenerate: all 25 records were tool calls).

## §4 The readout heads — what they actually measure

Labels (from `store/replay.py`): **conf** = the mean of Qwen's own
chosen-token probabilities across the response (how sure Qwen was about
the words it chose); **effort** = log1p of the reasoning-token count;
**intent** = a surface heuristic (tool / answer / clarify / refuse).

**Design caveat (important):** the readout heads read the *final* hidden
state — i.e. after the twin has seen the *whole* exchange. Consequence:

- **intent ≈ a read-off** — the tool-call markup is literally in the input
  text.
- **effort ≈ counting** — the reasoning tokens themselves are in the
  input.
- **conf is the only genuine inference head** — Qwen's probabilities are
  not in the text anywhere; the twin must learn the text → distribution
  mapping from experience, and its conf head piggybacks on the twin's
  *own* learned next-token distribution ("how peaked is *my* distribution
  here?"). That is why conf is expected to look sane last.

**Open design option:** move the intent/effort readouts to the position
right BEFORE generation (prompt only), making them *true* predictions
("given only the prompt, what will Qwen do / how hard will it think?").
Not built. Decision pending (§6).

**Where the probabilities live** (context for why conf is hard): inside
vLLM's GPU, transiently, at generation (the full 248,320-dim softmax per
token, normally discarded); persisted only as a *slice* in the tap records
(top-20 + chosen-token `lp`; the rest is the "other bucket" =
1 − top-20 mass); and, after training, inside the twin itself as its own
next-token distribution. The text is a lossy shadow of the distribution —
the same words can carry p = 0.99 or p = 0.45; the difference is only
visible in the `lp` values, never in the words.

## §5 Caveats (known, documented)

- **Reader-level vs weight-level held-out** — `offsets.json` lags the live
  trainer by up to the save cadence (25 steps / 5 min), and the
  checkpoint lags the offset. The first scorecard's tail was
  reader-level-held-out but likely partially in-sample at the weight
  level (all 25 records predated the checkpoint save). A clean measure
  = scoring against a checkpoint that clearly trails the frontier (e.g.
  tomorrow's traffic vs today's checkpoint). See
  `twin_methodology.md` open issue #6.
- **top1_agree uses the trainer's exact definition** (twin full-vocab
  argmax == Qwen's *sampled* token — includes Qwen's sampling noise); the
  vs-Qwen-top-20-argmax variant is reported separately (4.58% in the
  first run).
- **bf16 (train, CUDA autocast) vs fp32 (CPU eval)** — tiny numerical
  differences vs the train log are expected, not bugs.

## §6 Open decisions (owner)

1. **Scorecard cadence** — one command, ~1 min CPU: automate it (daily
   cron) or run on demand?
2. **Pre-generation readouts** — move intent/effort to before-generation
   positions (true predictions) or keep the current read-off design?
3. **Novel-prompt probe** (§2 item 5) — schedule once the archive has a
   few more days of varied data.

## Conventions
- Scorecard numbers go to `docs/tracker.md` (never conversation-only) and
  one row in `data/eval_scores.csv`.
- Full metric definitions: `docs/twin_methodology.md` §6 "Evaluation".
- `evaluate.py` stays inference-only and CPU-by-default (shared-GPU ground
  rule; see AGENTS.md "The vLLM on this box").
