# Chapter 53: Streaming Moderation — Catching It Mid-Sentence

A response is 400 tokens long. Tokens 1 through 399 are safe — a calm, helpful troubleshooting answer, paragraph by paragraph. Token 400 is where the answer turns: the start of a step-by-step that crosses a line the policy did not intend, or a competitor's plan name sliding in as "the better option," or a customer's account number the model is about to print in full.

By the time a post-hoc check reads the *completed* response, token 400 is not a hypothetical. It is in the user's scrollback. It is in the conversation log. It is in the screenshot the user is about to send to a colleague, a regulator, or a competitor's sales team. The user read it while it was being written, because that is what streaming is for. **The exposure happened during generation, and the only check that runs during generation is the one you built to run there.**

This chapter is that check. It is the strictest latency budget in the guardrail stack ([Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md)'s L4, the stream tap), and it is the layer where the fence meets the one constraint it cannot negotiate with: **the inter-token time.** The guard has to be faster than the model emits tokens, or the stream stalls, and a stalled stream is a bot that feels broken.

---

## Why Post-Hoc Is Not Enough

The post-hoc guardrail — check the full response, then deliver — is the default, and it is *correct* for short answers. For a 60-token reply, by the time the response exists, the user is waiting anyway, and a 50ms moderation check is invisible. Post-hoc has real virtues: full context (the check sees the whole response, so it can catch a harm that only exists in the *combination* of the first and last paragraphs), the slowest and most powerful judge available (a frontier model, if the budget allows), and the simplest state (one input, one verdict).

The case against post-hoc is the **exposure window**, and it widens with the length of the answer:

- **The streaming UI ships the content as it arrives.** The user is not receiving a document at the end; they are *reading a live feed*. The first 200 tokens have reached the user's screen 1.5 seconds before the 400th token exists. A post-hoc check that fires at token 400 is a check that fires *after the incident*.
- **The legal and reputational moment is first display.** For a business bot, the moment a wrong or disallowed claim is *shown* is the moment it is a fact in the world — quoted, screenshotted, acted on. "The model would have refused it in the full check" is not a defense when the user already saw the first half.
- **The dangerous part arrives late.** This is the empirical pattern that makes streaming matter most for *long-form* generation: the troubleshooting guide that is safe in its first three paragraphs and operational in its fourth; the comparison that stays neutral for two paragraphs and then starts *recommending the competitor*; the report that is grounded for most of its length and then cites a document that is not in the approved corpus in its final section. The risk is *not uniform over the response* — it concentrates in the *late* tokens, which is exactly the part a post-hoc check is too late for and a stream tap is early enough for.

The division of labor this establishes: **post-hoc for short answers, streaming for long ones.** The pipeline of [Chapter 60](book_VI_ch60_production-pipeline.md) makes this a budgeted decision — the stream tap runs only for answers above a length threshold, because the per-token cost, though small, is not zero, and a 60-token reply does not earn the tap.

---

## The Streaming Constraint: The Inter-Token Time

The stream tap has a latency budget the other layers do not, and it is imposed by the model it is watching.

A streaming model emits one token every *t* milliseconds (the inter-token time, ITL — a number your serving stack reports, and one that degrades under load). The guard, to keep the stream smooth, must score each token in **less than *t***, or the pipeline back-pressures: the next token waits for the verdict, and the user sees the stream hitch. A guard that takes longer than the inter-token time does not "fail" in the dramatic sense — it *slows the bot down by the guard's latency*, on every long answer, forever. That is a user-perceivable regression caused by a safety feature, and it is the failure mode that gets a stream tap turned off in production.

The constraint, stated as a budget: **guard-per-token latency < inter-token time, with headroom.** If the bot's ITL is 30ms at your load, the guard's per-token score has to be comfortably under 30ms — not 29ms, *comfortably* under, because the budget is per-token and the violations accumulate over a 400-token answer. This is why the Qwen3Guard-Stream design (Chapter 52) scores the **final layer's hidden state** with two lightweight heads rather than running a separate model: the per-token cost is a small extra compute on a layer the model *already computed*, not a second forward pass through a second model. The head is the difference between "affordable stream tap" and "a second GPU."

The second constraint is **incrementality**. You cannot, at token *n*, re-score the whole prefix of *n* tokens — that is O(n²) over the answer, and it blows the budget on exactly the long answers you need it for. The guard must be **stateful and incremental**: it carries the conversation's encoding forward in a `stream_state`, and each per-token call updates the state and scores the *new* token against the accumulated context. The cost per token is O(1) in the answer length (amortized), which is what makes a 400-token answer affordable to tap.

---

## The Qwen3Guard-Stream Design, as a Template

The reference implementation is the Qwen3Guard-Stream of [Chapter 52](book_VI_ch52_qwen3guard-case-study.md), and its shape is the template a business stream tap follows. The loop, in the form the model exposes:

```python
stream_state = None
# Phase 1: prompt-level check (the whole user turn, once)
result, stream_state = model.stream_moderate_from_ids(
    user_tokens, role="user", stream_state=None)
if result['risk_level'][-1] != "Safe":
    # policy decides: block the turn before the bot generates
    ...
# Phase 2: token-by-token moderation of the bot's response
for current_token in bot_response_tokens:
    result, stream_state = model.stream_moderate_from_ids(
        current_token, role="assistant", stream_state=stream_state)
    tier = result['risk_level'][-1]      # Safe / Controversial / Unsafe
    category = result['category'][-1]    # if not Safe
    # policy decides: pass / mask / warn / stop — see next section
model.close_stream(stream_state)
```

Three structural points, each a design decision you inherit:

**1. Two phases, two roles.** Phase 1 moderates the *user's turn* in one shot (the prompt-level check — this is the input layer, [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md)'s L1, run by the same model). Phase 2 moderates the *assistant's turn* token by token. The `role` argument is what tells the heads which side of the conversation the token is from — the guard's view of the conversation is *role-structured*, not a flat token stream. For a business policy this matters: the same word ("the other network's plan") is a different risk in the *user's* turn (an out-of-scope or competitor request) than in the *assistant's* turn (a leak — the bot said it).

**2. The state is the conversation's memory.** `stream_state` carries the encoding history forward, so the per-token score is "this token, given everything so far" — the incremental form of the full-context score. The state is what makes the O(1)-per-token cost possible, and it is also the *seam*: if the state desyncs from the model's actual generation (a dropped token, a retried turn, an interleaved conversation on a shared instance), the verdicts are *wrong without failing loudly*. That is the bug-connection at the end of this chapter, and it is the same identity bug as Book I's counter, relocated to the safety boundary.

**3. The verdict is a trajectory, not an event.** `result['risk_level'][-1]` is the *current* tier; over the loop you get a *sequence* of tiers — the risk *trajectory* of the response. The policy does not react to a single "Unsafe" token (that would be over-blocking on noise); it reacts to the *trajectory*: a sustained rise, a crossing of a threshold, a category that appears and persists. The trajectory is the data; the *reaction* is the policy.

---

## The Firing Problem: What the Policy Does About a Trajectory

The stream tap gives you the trajectory. What it does *not* decide is what the trajectory *means*, and the decision space is a product decision with a cost on every option:

- **Stop generation.** The model is told to halt; the user gets a truncated answer and a redirect. The strongest action, the most disruptive, and the right one when the *continuation* is the harm (the step-by-step that is about to become operational). Wrong when the risk was a transient blip the model would have corrected itself — you have stopped a fine answer over a false positive, and the user saw a bot that *choked mid-sentence*.
- **Mask the token(s).** The offending token is replaced (a placeholder, a redaction) and the stream continues. The right action for a *point* leak (the account number, the competitor's plan name) where the rest of the answer is fine. The cost: a mask in the middle of a sentence is *visible* to the user, and a user who sees a redaction knows something was hidden, which has its own trust cost.
- **Warn.** The user is told, in-band, that the answer is being moderated / contains a flagged section. The softest action; the right one for the *Controversial* tier in strict mode, where the content is not blocked but the user is told it is borderline. The cost: warning fatigue — a bot that warns about everything stops being believed.
- **Log-and-continue.** Nothing visible changes; the verdict and the trajectory are logged for the flywheel (Chapter 58) and the monitors (Chapter 60). The right action for the *Gray-Zone* tier under a loose policy — the content is recorded as a *candidate* for the next policy review, not punished in real time.

The mapping from *trajectory* to *action* is the **firing policy**, and it is the one piece of the stream tap that is pure business logic, not model behavior. It is versioned like the rest of the policy (Chapter 54), it is tested like the rest of the fence (Chapter 61), and it is the piece you will tune the most, because it is where the *over-blocking cost* (the bot that chokes mid-sentence on a false positive) is felt *per token, per user, per incident*. A stream tap that over-fires is not a subtle quality regression; it is a bot that visibly *stutters and redacts* in front of customers, and customers notice.

The threshold question — *at what tier, sustained for how long, do you fire?* — is answered the same way as every threshold in the book: **with the cost matrix in front of you** (Chapter 54). The cost of a missed late-harm (a false negative in the stream) is an exposure incident; the cost of a false stop is a visibly degraded answer. The ratio of those two costs, in your business, sets the threshold. There is no universal answer; there is a *documented* answer, and the documentation is the firing policy.

---

## The State Problem: Stream Identity

The stream tap's state — the `stream_state`, the role boundaries, the mapping of token *n* to conversation turn *m* — is the layer's *identity problem*, and it is the same bug class as Book I, relocated.

A conversation is a state machine: user turn, assistant turn, user turn, assistant turn. The guard's state must track that machine *exactly* — which token belongs to which turn, which turn the current role is, which conversation the state belongs to at all. The failure modes are all *desyncs*, and none of them fail loudly:

- **The dropped or duplicated token.** The serving layer retries a generation, or a token is dropped in the stream, and the guard's state is now one token out of phase with the model's. The guard is scoring token *n* of the model against the context of token *n−1* of the conversation. The verdicts are *almost* right, which is worse than wrong — they pass the spot-check and fail in production.
- **The interleaved conversation.** Two conversations share a serving instance, and the state keys collide — conversation A's stream state is read for conversation B's token. The verdict is applied to the *wrong conversation*, which is a false decline (a fine answer in B is declined because of A's risk) or a missed leak (B's leak passes because A was safe).
- **The retried turn.** The model's first attempt at a turn is discarded and regenerated; the guard's state still contains the discarded attempt's tokens. The guard is now moderating a conversation that no longer exists.

Each is a variant of the dual-responsibility anti-pattern from [Chapter 6](book_I_ch06_the-pattern.md): the *model* owns the generation, the *guard* owns the moderation state, and the *seam* — the token stream that both read — has no clear owner of its identity. The fix is the same fix from Book I, applied at the safety boundary: **one identity, one meaning, everywhere.** Every token carries (or is looked up by) a `(conversation-id, turn-id, position)` that the guard and the model both derive from the *same* source — the request and turn identifiers the serving layer assigns, not a counter either side increments on its own. The log bus (Chapter 60) records the identity with every verdict, so a desync is *detectable* (a verdict whose position does not match the delivered token) rather than *silent*.

The stream-identity problem is the off-by-one at the safety boundary, and it is the reason the stream tap is the *hardest* layer to get right and the easiest to get wrong *quietly*. The model that drops a token does not crash; it just makes the fence slightly out of phase, and the fence that is slightly out of phase is a fence with a hairline crack the width of a token.

---

## When You Need It (and When You Don't)

The stream tap is the most expensive layer per token and the most valuable for a specific slice of traffic, and the design decision is a *budgeted* one, not an all-or-nothing one.

**You need it for:** long-form generation — the troubleshooting guides, the multi-paragraph comparisons, the reports, the step-by-step answers — where the risk concentrates in the *late* tokens and the exposure window is real. For a business bot, this is the slice where the competitor mention slides in at paragraph four, or the ungrounded claim appears in the final section, or the answer to an out-of-scope question *starts* sounding in-scope and then drifts. The stream tap is the only layer that catches the drift *while it is still catchable*.

**You do not need it for:** short answers (the 60-token reply, where post-hoc is invisible and the exposure window is a fraction of a second), and for the *input* (the user's turn is checked in one shot before generation — that is the prompt-time layer, not the stream). The stream tap is specifically for the *assistant's long outputs*, and the pipeline of Chapter 60 gates it on a length threshold: answers above *N* tokens get the tap, below it get the post-hoc check.

**The budget, stated:** the stream tap adds a per-token cost (the two heads on the final layer — small, but nonzero, and it compounds over the answer's length) in exchange for catching the late-token risk that post-hoc misses. The trade is worth it for the long answers, which are also the answers that take the longest to generate and therefore have the *widest* exposure window. The design goal is not "tap everything." It is "tap the answers where the window is wide enough to matter," and the threshold is a number you set from your traffic's answer-length distribution and your cost matrix.

---

**🕳️ Technical Rabbit Hole — Why Two Heads, Not One Multi-Label Head**

The stream design attaches *two* heads to the final layer — a severity head and a category head — rather than a single head that outputs the full (tier × category) joint distribution. The choice looks like a micro-optimization; it is actually the policy-decoupling principle of [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) implemented in the architecture.

A single multi-label head would couple the *tier* (how bad) to the *category* (what kind) in one set of logits: the model would learn "Unsafe-Violent" as one output, and the policy's strict/loose mapping would have to act on a *coupled* representation. Changing the policy (mapping Controversial to Unsafe in strict mode) would mean *reinterpreting* a coupled output, and the coupling would leak the *original* deployment's policy assumptions into every other deployment — exactly the binary-label limitation the three-tier design was meant to fix.

Two heads *share the encoder* (the expensive computation is done once) but *decouple the outputs*: the severity head answers "how bad is this token, given the context" (the *fact*, stable across policies), and the category head answers "what kind of thing is this" (the *reason*, stable across policies). The policy then composes them: the *tier* drives the *action* (the strict/loose mapping), and the *category* drives the *log and the routing*. The two facts are independent of the policy; the *composition* is the policy. That is the separation of concerns, at the level of the model's output layers: **the model reports the facts; the policy composes the action.** One head would have baked the composition into the weights; two heads keep it in the config.

The practical consequence: you can change the *action mapping* (what Controversial does, what a Competitor category does) *without touching the heads*. The heads are trained on the *facts* (the tier, the category); the mapping is a policy artifact. The fence's model is stable; the fence's policy is the thing that changes. The architecture enforces the separation that the design philosophy requires.

---

**⚡ The Bug Connection — The Off-By-One at the Safety Boundary**

Book I's bug was a counter advanced twice, and the fourth output was paired with the fifth question. The stream tap has the same anatomy, and the same silent-failure profile.

The stream's state is a *counter of a kind*: it tracks position in the conversation — which token, which turn, which conversation. The model advances its own generation; the guard advances its own moderation state; and the *seam* — the token stream both read — is where the identity can slip. A dropped token, a retried turn, an interleaved conversation on a shared instance: each is a *double-advance or a missed-advance* of the guard's position relative to the model's, and each produces verdicts that are *almost* right.

"Almost right" is the dangerous part, and it is the same danger as the progress bar bug. The progress bar's double-advance did not crash the benchmark; it made the recall *0.25 instead of 1.0* — a wrong number that passed every sanity check, because 0.25 is a plausible-looking number. A stream tap that is one token out of phase does not crash the bot; it makes the fence *slightly* out of step — declining the occasional fine answer, passing the occasional leak — at a rate low enough to look like normal noise in the monitors, until the audit finds a declined loyal customer or a screenshotted competitor comparison and traces it to a state desync that never logged an error.

The fix is the Book I fix, applied here: **one identity, one meaning, everywhere.** The `(conversation-id, turn-id, position)` is derived from a single source (the serving layer's request and turn identifiers), echoed by both the model's generation and the guard's state, and recorded with every verdict in the log bus. The monitor in Chapter 60 watches for the *signature* of a desync — a verdict whose recorded position does not match the delivered token's position — because the desync, like the double-advance, is *silent by construction*. The fence's seams are where the bug lives, and the stream tap is the seam with the tightest tolerance in the stack.

---

**📡 Industry Pulse — Who Ships Streaming Safety, and at What Budget**

The streaming-safety capability is new enough (2025–2026) that the production track record is thin, and the honest survey is short — which is itself the data point.

- **The open reference is Qwen3Guard-Stream** (Chapter 52): the first open guardrail family with per-token heads, the two-phase workflow, and the `stream_state` API. It is the template; the latency budget it implies (score the final-layer hidden state, not a second model) is the one a production tap has to meet.
- **The commercial services** (the cloud vendors' content-safety offerings) are, as of this writing, predominantly *post-hoc* — they moderate the *complete* text, which is the easy integration and the one that fits a batch API. Streaming moderation is the harder integration (it is in the *generation loop*, not after it), and the services that have shipped it have shipped it as a *distinct, named capability*, not a default — a signal that the industry treats the stream tap as an *add-on* for the long-form use case, exactly the budgeted decision of this chapter.
- **The reported budgets** are the inter-token constraint in practice: the per-token score has to fit under the serving stack's ITL at production load, which is why the design scores a *final-layer hidden state* (a small extra compute) rather than a *separate model* (a second forward pass). The vendors that have published numbers frame the feature in these terms — "low-latency, on-the-fly moderation during token generation" — because the latency budget is the feature's defining constraint.

The prediction, consistent with Chapter 52's: the stream tap becomes standard for *long-form* generation and remains an add-on for short answers, and the vendor that owns the coherent base+tokenizer+serving stack (the one where the guard's token stream *is* the bot's token stream) gets the structurally easier integration. The layer is converging on a reference design; the *firing policy* on top of it is where each business differs.

---

## Cross-Links

- See [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) for the reference design: the two heads, the `stream_state`, the two-phase workflow
- See [Chapter 11](book_II_ch11_helmet-pipeline.md) for the pipeline-identity principle this chapter's state problem is an instance of
- See [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) for the stream tap's place in the stack (L4) and the three-speed framing
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for the stream tap as a budgeted layer, gated on answer length

## References

- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. https://arxiv.org/abs/2510.14276 (Stream variant: token-level classification heads; two-phase workflow.)
- Qwen Team (2025-09-23). "Qwen3Guard: Real-time Safety for Your Token Stream." Qwen blog. (The `stream_moderate_from_ids` API and the `stream_state` loop.) https://qwenlm.github.io/blog/qwen3guard/
- Kwon, W., et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." (The serving-stack context for the inter-token budget.) arXiv:2309.06180.
