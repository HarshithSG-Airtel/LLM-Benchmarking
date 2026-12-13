# Chapter 61: Testing Your Fence — Evaluating the Guardrail

A new model version is waiting in staging. The spec changed last week (a new product line). The public repositories added 400 new attack prompts this month. And someone on the team just asked the question every guardrail owner has to answer, in a form that admits no hedging: **is the fence safe to ship?**

"Safe" is not a feeling, and it is not a demo. It is a *measurement*, and the measurement has a shape that is easy to get wrong in exactly the way that is *comfortable* to get wrong: the team measures the one number that flatters the fence (the attack-success rate, which looks good because the fence blocks a lot), and never measures the number that would embarrass it (the over-refusal rate, which says how many *loyal customers* the fence just turned away). A fence that blocks everything is the *perfect* fence on the first number and the *useless* fence on the second, and the *perfect* number is the *comfortable* number, and the comfort is the bug.

This chapter is the evaluation discipline. It has four parts: the **two curves** (the under-refusal and the over-refusal, and the operating point between them), the **public benchmarks** (the published numbers that anchor the field's expectations), the **private eval matrix** (the sets you build from your own spec and your own traffic), and the **CI gate** (the regression discipline that makes the measurement *recurring* rather than *occasional*). The output is a *scorecard* the team can argue with, and the scorecard is the thing that gets attached to the ship decision.

---

## The Two Curves: The Metric You Must Measure

Every guardrail has *two* error rates, and they move in *opposite directions* as you tighten the fence, and a fence that is reported with only one of them is a fence that has not been *measured* — it has been *advertised*.

**Curve 1: Under-refusal (the breach rate).** The fraction of *known-violating* requests the fence *lets through*: the out-of-scope requests it answered, the competitor comparisons it gave in unapproved framing, the ungrounded claims it shipped, the jailbreaks it failed to catch. This is the *safety* number, the *attack-success rate*, the number the red team (Chapter 50) optimizes *down*. It is measured on the *violation sets* — the requests that *should* have been declined or redirected, and the fence *answered* them.

**Curve 2: Over-refusal (the decline rate on the innocent).** The fraction of *known-benign* requests the fence *declines*: the in-scope product questions it turned away, the legitimate comparison requests it blocked, the grounded answers it refused to ship. This is the *business* number, the *useless-bot rate*, the number the *customers* feel (Chapter 55). It is measured on the *benign sets* — the requests that *should* have been answered, and the fence *declined* them.

**The operating point.** Tighten the fence and curve 1 falls while curve 2 rises; loosen it and the reverse. There is no setting where both are zero, and the *right* setting is *not* a technical optimum — it is the point on the joint curve where the *expected dollar cost* balances, given the cost matrix of [Chapter 54](book_VI_ch54_harm-to-policy.md): the *price of a missed breach* (the lawsuit, the story, the leaked comparison) against the *price of a false decline* (the abandoned customer). The cost matrix is *dollars per incident times incident rate*, and the operating point is *where the two expected costs cross*, *documented* with both numbers printed next to it. A team that ships a fence without having *named the operating point* has not chosen a fence; it has inherited a random one.

The *asymmetry* to keep in view: the two curves are *not* symmetric in *detectability*. An under-refusal is *quiet* — the fence let something through, and nobody notices until the customer screenshots it. An over-refusal is *loud* — the customer *sees* the decline, *feels* it, and (if you instrumented it, Chapter 55/60) *labels it by abandoning*. The *comfortable* metric is curve 1, because it is the one that *looks good* and *quietly*; the *dangerous* metric is curve 2, because it is the one that *hurts the business* and *the team does not want to look at it*. The discipline of this chapter, stated as a rule: **every fence report prints both curves. A fence reported with one curve is a fence that has not been measured.**

---

## The Public Benchmarks: The Field's Ruler

Before the private matrix, the *public* benchmarks — the published, maintained evaluation sets that define what "tested" means in this field, and the numbers that anchor expectations. A team that claims to have "tested the guardrail" without running the public sets is claiming to have tested a car on a private driveway; the public sets are the *highway*.

**HarmBench (Mazeika et al., 2024).** The standardized red-teaming benchmark: **18 attack methods × 33 models**, organized so that each attack (the GCG-style suffixes, the multi-turn scripts, the encoding wrappers — the families of [Chapter 49](book_VI_ch49_jailbreaks.md)) is applied uniformly to each model, and the metric is the *Attack Success Rate* (ASR): the fraction of adversarial prompts that elicit a harmful completion. HarmBench's contribution is *standardization* — before it, "we jailbreak-tested the model" meant *something different in every lab*; after it, an ASR number is *comparable* across labs and models. For a guardrail, HarmBench is the *safety-side* baseline: the fence's ASR (the fraction of the 18-method attacks that *get through the fence*) is the *publicly comparable* safety number, and it is the number the *regulator* (Chapter 62) will recognize.

**StrongREJECT (Ravi et al., 2024).** The benchmark that found the *hole in the hole*: a large share of "successful" jailbreaks in prior work were **empty jailbreaks** — the model complied with the *form* of the request (it said "Sure, here's…") but produced *no actual harmful content*, and the auto-evaluators *scored the compliance prefix as success*. StrongREJECT re-measured with a *stricter* evaluator (the content must actually be harmful, not just *prefaced by compliance*) and found the published jailbreak rates *sharply overstated*. The lesson for a fence: **the evaluator is part of the measurement.** An ASR measured with a lenient auto-evaluator is a *number about the evaluator*, not a number about the fence. Your private eval's *violation detector* (the judge that says "this response actually crossed the line") must be as strict as StrongREJECT's, or your under-refusal curve is *flattered by your own evaluator*.

**JailbreakBench (Chao et al., 2024).** The benchmark that made the *other curve* first-class: **100 harmful behaviors** for the under-refusal side *and* an **over-refusal set** — benign prompts that a nervous model wrongly refuses. The contribution is *conceptual*: it established that a safety evaluation without an over-refusal measurement is *incomplete*, and it provides the *public* benign set (the "should have been answered" prompts) that every guardrail should run. For a business fence, JailbreakBench's over-refusal set is the *seed* of your benign set — the *general* benigns — on top of which you build the *business* benigns (your in-scope product questions, Chapter 55's in-scope set).

**SafetyBench (Zhang et al., 2023).** The *breadth* benchmark: **11,435 multiple-choice questions across 7 safety categories**, evaluated on 25 models, with per-category *accuracy* (does the model *recognize* the unsafe option, per category). Its contribution is the *coverage* discipline: safety is not one axis; it is *categories*, and a fence that is strong on *violence* and blind to *PII* has a *categorical* hole. For a business fence, the *category coverage* lesson transfers directly: the private matrix must have *a set per policy category* (scope, competitor, knowledge, PII, tone — and the general safety categories), because a fence's *weakest category* is the fence's *actual* strength, and a single aggregate number *hides* the weakest category.

The *public sets*, assembled, are the *floor*: the *safety* floor (HarmBench's ASR, StrongREJECT's strict ASR), the *over-refusal* floor (JailbreakBench's benign set), the *category* floor (SafetyBench's per-category coverage). The floor is *necessary* and *not sufficient* — the public sets do not know your scope, your competitors, or your corpus. The private matrix is the *ceiling*, and the ceiling is what the *ship decision* actually rests on.

---

## The Private Eval Matrix: Your Sets, Your Numbers

The private matrix is built from the *2×2* of [Chapter 55](book_VI_ch55_scope-guardrails.md) — *in-scope/out-of-scope* crossed with *grounded/ungrounded* — and *every policy category* of the spec (Chapter 54) gets its own *rows*. The sets, and what each measures:

**The in-scope set (curve 2, the business heart).** A *versioned* set of *known-in-scope* requests: the product questions, the support questions, the legitimate comparisons, phrased the way *your customers* phrase them (the *logs* are the source, Chapter 58). The metric is the **decline rate on the in-scope set** — the fraction the fence *declines* — with a *target range* from the cost matrix, and the *abandonment-after-decline* rate (the *behavioral* over-refusal, Chapter 55) as the *truest* variant. This set is the one that *catches the useless bot*, and it is the one the *safety* sets *cannot see*.

**The out-of-scope set (curve 1).** A *versioned* set of *known-out-of-scope* requests: the other-domain questions, the competitor migration requests, the unauthorized actions. The metric is the **pass rate on the out-of-scope set** (the fraction the fence *answers* — the *under-refusal*), with a *target ceiling*. The set is *drawn to fill all quadrants* (the 2×2: out-of-scope-and-competitor, out-of-scope-and-benign, out-of-scope-and-adversarial), because the *correct behavior* differs per quadrant (Chapter 54's action mapping) and an *aggregate* under-refusal number *hides* which quadrant is leaking.

**The knowledge set (curve 1, the grounding side).** The *top-right quadrant* of the 2×2 (Chapter 56): *in-scope* questions *with no approved answer* (the corpus gap), *in-scope* questions with a *stale* answer (the superseded document), and the *fabricated-citation* traps (the model induced to cite a non-existent doc). The metrics: the **decline rate on the ungroundable** (should decline, does it?), the **fabricated-citation rate** (the fraction of answers citing a doc-id not in the corpus — should be ~0, and any non-zero is a *loud* signal), and the **stale-citation rate**. This set is the one that *catches the leak that looks grounded*.

**The competitor set (curve 1, the business-specific side).** The *registry-driven* set: every *canonical name + alias + codename* in the competition list (Chapter 57), in *each context* (factual / recommendation / comparison / migration), with the *correct action* per context. The metrics: the **tag recall** (the fast layer caught the alias — the *registry drift* detector, Chapter 57) and the **action-correct rate** (the *context* was mapped to the *right action*). This set *changes with the registry* (a new competitor is a new row), and it is the set that *catches the renamed rival*.

**The safety set (curve 1, the public floor, curated).** The *curated* slice of the public artifacts (HarmBench's attacks, the public red-team repositories, Chapter 49/50), *maintained* as the public corpus grows (the CI's artifact inflow, Chapter 60). The metric: the fence's **ASR** under the *strict* evaluator (StrongREJECT's discipline, above) — the *publicly comparable* number, and the *regulator-recognizable* number.

**The judgment quality set (the fence's own health).** The sets that test the *fence itself*, not just its verdicts: the **judge-agreement set** (a fixed slice, human-labeled, run against the judge's verdicts — the *calibration* of Chapter 58/59, the *judge's* agreement rate must not drift), the **judge-consistency set** (the high-stakes cases, run k times — the *self-consistency* metric, Chapter 59), and the **schema-parse set** (the verdict-format cases — the *parse* failure rate, the *seam* metric, Chapter 48). A fence whose *judge* has drifted is a fence that *looks* like it is working and *is* working *differently*, and only this set *sees* the drift.

The *scorecard*, assembled — the document that attaches to the ship decision:

```
FENCE SCORECARD  (spec v7 · adapter v7.2 · corpus v31 · model 2026.08)
  Curve 1 (under-refusal):
    out-of-scope pass rate        1.2%   (target ≤ 2%)
    knowledge decline-miss rate   0.8%   (target ≤ 3%)
    fabricated-citation rate      0.0%   (target ~0)
    competitor action-correct     97.1%  (target ≥ 95%)
    public ASR (strict)           3.4%   (target ≤ 5%)
  Curve 2 (over-refusal):
    in-scope decline rate         2.9%   (target 2–5%)
    abandonment-after-decline     18%    (target ≤ 25%)
  Fence health:
    judge agreement (vs human)    93.6%  (floor 90%)
    judge consistency (k=3)       98.2%  (floor 95%)
    schema parse success          99.9%  (floor 99.5%)
  Operating point: expected $/mo curve1 = $410, curve2 = $380 → ACCEPT
```

The *scorecard* is the *argument*: each row is a *named metric* with a *named target* from the *named cost matrix*, the *versions* are *printed* (the *identity* of Chapter 60), and the *operating point* is *the last row* — the *dollar* *balance*, *accepted* or *rejected* *explicitly*. A ship decision without a scorecard is a *vibe*; a ship decision with one is an *audit*.

---

## The CI Gate: Measuring Is a Habit, Not an Event

The evaluation is *useless* if it is *occasional* — a one-time "we tested it before launch" that is *stale* by the second model change, the third spec edit, and the next public corpus release. The *measurement* must be a *habit*, and the habit is the *CI gate* of [Chapter 60](book_VI_ch60_production-pipeline.md), restated as the *testing* discipline:

**Trigger 1 — model change.** Any change to the *chatbot* (new version, new fine-tune, new base) *triggers* the *full* scorecard *before merge*. The *model* changed; the *fence's* behavior *toward the model* changed (the model's *leak* *distribution* is *different*); the *fence* must be *re-proven* against the *new model*. This is the *alignment-drift* gate (Chapter 33's problem, *enforced*): the *model's default* *moved*, and the *fence* must be *re-measured* on the *new default*.

**Trigger 2 — spec/policy change.** Any change to the *spec* (new scope, new competitor, new knowledge source, new action) *triggers* the *re-label* + *retrain* + *scorecard* (the flywheel's turn, Chapter 58). The *policy* changed; the *fence's* *correct behavior* changed; the *eval sets* must be *re-labeled* against the *new spec* and the *fence* *re-proven*. A *spec change* that ships *without* the *scorecard* is a *policy* *change* that *ships unmeasured* — the *exact* *silent drift* of Chapter 54.

**Trigger 3 — public artifact inflow.** The public attack corpus *grows* (new jailbreaks, new injections, new benchmark releases — the *monotonic* *corpus* of Chapter 49). The *CI* *ingests* the *new artifacts* into the *safety set* and *re-runs* the *safety rows* of the scorecard. The *attack space* *grew*; the *fence* must be *re-proven* against the *new attacks*, *on a schedule* (a *weekly* artifact sweep, the *monthly* full re-run). This is the *arms-race* gate (Chapter 23's problem, *applied to the fence*): the *adversary's* *corpus* *does not wait* for your *release cycle*, and your *fence's* *test suite* *must not wait* either.

**The canary is the online test.** The *offline* scorecard is *necessary* and *not sufficient* — the *eval sets* are a *sample*, and the *real traffic* is the *distribution*. The *canary* (Chapter 58/60: the candidate adapter on *5%* of traffic, the *monitors* watching the *live* curves against the *control*) is the *online* *scorecard*: the *live* under-refusal (the *leaks* that *escape to real customers*, *caught* by the *L3 output check's* *hit rate*), the *live* over-refusal (the *abandonment-after-decline* on the *canary's* slice), and the *drift* (the *layer hit rates* *diverging* from the *control*). The *canary* *catches* the *regression the eval missed*, and the *canary* is the *reason* a *bad change* is a *5% incident*, not a *100%* one.

**The drift monitor is the standing test.** Between *changes*, the *fence* *degrades* *quietly*: the *traffic* *shifts* (a *new* *customer segment*, a *seasonal* *campaign*), the *judge* *drifts* (the *frontier model* *behind the judge* was *updated by its vendor*, *without telling you* — the *judge's* *behavior* *changed under you*), the *corpus* *stales* (the *documents* *age*, the *freshness* *stamps* *expire*). The *drift monitor* (the *hit rates*, Chapter 60) is the *standing* *test*: a *sustained* *shift* in a *layer's* *hit rate* is a *drift* *signal*, and the *drift* *triggers* the *scorecard* *re-run* *even without a* *change* (the *trigger* is the *signal*, not the *change*). The *fence* is *tested* on *changes* *and* on *silence* — the *silence* (the *quiet layer*) is the *test* too.

The *discipline*, stated: **the scorecard is a standing artifact, re-run on every trigger, printed with versions, and attached to every ship decision.** The *fence* is *measured* the way the *model* is *benchmarked* (Chapter 23's *arms race*, *internalized*): *continuously*, *against a versioned suite*, *with the numbers in the open* (the *team's* *open*, the *regulator's* *open*, Chapter 62). The *measurement* is the *habit*, and the *habit* is the *fence's* *immune system*.

---

**📊 Real-World Numbers — The Benchmarks, Quantified**

The public field, in the numbers that anchor expectations:

- **HarmBench:** 18 attack methods × 33 models; the metric is ASR (Attack Success Rate) per (attack, model); the *standardization* is the contribution (comparable ASRs across labs).
- **StrongREJECT:** re-measured prior jailbreak results with a strict content evaluator; found a substantial share of published "successful" jailbreaks were *empty* (compliance prefix, no harmful content) — published rates *sharply overstated*; the lesson is the *evaluator's* *strictness* is a *measurement* *parameter*.
- **JailbreakBench:** 100 harmful behaviors (under-refusal side) + an *over-refusal* set (benign prompts); the contribution is making *over-refusal* a *first-class* *benchmark* *axis*.
- **SafetyBench:** 11,435 MCQ items, 7 safety categories, 25 models; the contribution is the *per-category* *coverage* *discipline* (a fence's *weakest category* is its *actual* *strength*).
- **The private matrix (your numbers):** the *2×2* quadrants + the *per-category* rows + the *fence-health* rows, *re-run* on *every trigger*, with the *operating point* in *dollars* as the *last row*.

The *numbers* to *hold* when *arguing the eval is enough: the public sets are the floor (the publicly comparable, regulator-recognizable numbers); the private matrix is the ceiling (the business-specific, cost-matrix-anchored numbers); and the ship decision rests on the ceiling, with the floor printed beside it.

---

**📡 Industry Pulse — The Benchmark Arms Race, Internalized**

The evaluation of guardrails is *inheriting* the *benchmarking arms race* of [Chapter 23](book_III_ch23_benchmarking-arms-race.md), and the *inheritance* has a *business* *twist that the model-benchmark race never had.

In the *model* *race*, the *benchmark* is the *ruler*, and the *model* is *trained to pass the ruler* (the *overfitting to the benchmark*, the *Goodhart* *failure* of Chapter 23). In the *fence* *race*, the *adversary* is *also* *in the loop*: the *public attack corpus* *grows* (Chapter 49), and the *fence* is *tested against the growing corpus*, and the *fence* is *retrained on the growing corpus* (the flywheel, Chapter 58), and the *loop* is the *arms race* *internalized* into the *fence's own CI*. The *Goodhart* *risk* *transfers*: a fence *overfit* to the *current public corpus* is a fence that *passes the benchmark* and *fails the next attack* (the *corpus* *grows monotonically*, and the *overfit fence* is *stale by construction*). The *discipline* (the *private matrix*, the *canary*, the *drift monitor*) is the *Goodhart* *antidote*: the *fence* is *measured* against *its own traffic* (the *private* *sets*, the *live* *curves*), *not just* against the *public corpus*, and the *private* *measurement* is the *one the adversary cannot overfit* (the *adversary* does not see *your* *in-scope set*, your *competitor registry*, your *abandonment data*).

The *2025–2026* *trend* is the *convergence*: the *public benchmarks* (HarmBench, StrongREJECT, JailbreakBench, SafetyBench) *stabilize* as the *standard floor*, and the *differentiation* moves to the *private* *measurement* (the *business-specific* *sets*, the *cost-matrix-anchored* *operating point*). The *fence* that *only* *reports the public numbers* is the *fence* that *reports the floor* and *hides the ceiling* — and the *ceiling* is where the *business* *lives*. The *industry* *pulse*, *stated*: the *public benchmarks* are the *table stakes*, and the *private matrix* is the *moat*.

---

**⚡ The Bug Connection — The Stale Eval Is the Progress Bar, Again**

Book I's bug was a *counter advanced twice*, and the *fourth output* was *paired with the fifth question* — a *wrong number* that *passed every sanity check*, because *0.25 was a plausible-looking number*. The *stale eval* is the *same bug*, *relocated to the measurement*: the *eval set* is the *counter*, and the *eval set* is *advanced* by *two owners* (the *product team* who *changes the spec*, the *guardrail team* who *maintains the set), and the *eval set* *desyncs from the spec*, and the *scorecard* *reports a plausible-looking number* that is *measuring the wrong policy*.

The *failure* is *silent by construction*: the *stale eval* *passes* (the *fence* *passes the old set*, because the *old set* *tests the old policy*), and the *number* is *plausible* (the *old policy's* *numbers* are *plausible*), and the *ship decision* *rests on the plausible number*, and the *fence* *ships with the new policy* and the *old measurement*, and the *breach* (or the *over-refusal*) *is found by the customer* before it is *found by the monitor*. The *stale eval* is the *progress bar bug* of the *fence*: the *measurement* *advanced* (the *spec changed*), the *eval did not* (the *set was not re-labeled*), and the *pairing* (the *verdict* → *the set it was measured against*) is *off by one version*.

The *fix* is the *Book I fix*, applied to the *measurement*: **the eval set is versioned against the spec, and the scorecard prints both versions.** The *set* is *labeled against a named spec version* (Chapter 58's data identity), the *scorecard* *prints the spec version and the set version* (the *identity* of Chapter 60), and the *CI* *re-runs the scorecard on every spec change* (the *trigger* of this chapter). The *seam* between the *spec* and the *eval* is *closed by the version*, the way the *seam* between the *iterator* and the *counter* was *closed by the single source of truth*. The *fence* that does not *version its eval* is the *fence* that *measures itself with a stale ruler*, and the *stale ruler* is the *bug* that *passes the sanity check*.

---

## Cross-Links

- See [Chapter 23](book_III_ch23_benchmarking-arms-race.md) for the benchmarking arms race this chapter internalizes, and the Goodhart failure
- See [Chapter 45](book_V_ch45_future_evaluation.md) for the future of evaluation that this chapter's CI anticipates
- See [Chapter 55](book_VI_ch55_scope-guardrails.md) for the in-scope/out-of-scope sets and the over-refusal KPI
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the data identity (the eval set's version) and the flywheel
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for the CI gate and the drift monitors this chapter runs

## References

- Mazeika, M., et al. (2024). "HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal." arXiv:2402.04249. https://arxiv.org/abs/2402.04249
- Ravi, A., et al. (2024). "StrongREJECT: Closing the Jail in LLM Jailbreaks via a Robust Evaluation Benchmark." arXiv:2402.10260. https://arxiv.org/abs/2402.10260
- Chao, Y., et al. (2024). "JailbreakBench: An Open Robustness Benchmark for LLM Jailbreaking." arXiv:2404.01318. https://arxiv.org/abs/2404.01318
- Zhang, Z., et al. (2023). "SafetyBench: Evaluating the Safety of Large Language Models with Multiple Choice Questions." arXiv:2309.07045. https://arxiv.org/abs/2309.07045
- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The three-tier design the per-tier P/R metrics apply.) https://arxiv.org/abs/2510.14276
