# Chapter 58: Fine-Tuning Your Guardrail — Building the Classifier

The day your guardrail changes from *someone else's* policy to *yours* is not the day you buy a bigger model. It is the day a small script runs on a single GPU for a few hours, and the 0.6B model that came out the other side knows what your business is.

The input to that script is a directory of labeled examples: thousands of (request, verdict) pairs, each verdict written against *your* spec — `Policy: DECLINE / Categories: SCOPE_OUT / Tier: Out-of-Scope / Action: decline-redirect:plans-page`. The model that comes out is a Qwen3Guard-Gen-0.6B with a thin adapter bolted on, and it answers, in its `Safety: / Categories: / Refusal:`-style format, with *your* categories in place of Qwen's. The whole operation costs less than a day of engineering time and a few dollars of GPU. This chapter is that operation, end to end: the data, the labeling, the training, the evaluation gate, and the flywheel that keeps it current.

This is the chapter the reader came for, and it is the payoff of everything before it. Part I gave you the *engine* (the family of [Chapter 51](book_VI_ch51_classifier-family.md), the reference design of [Chapter 52](book_VI_ch52_qwen3guard-case-study.md)). Part II gave you the *policy* (the three classes and the spec of [Chapter 54](book_VI_ch54_harm-to-policy.md)). This chapter is the *welding*: the process that attaches your policy to the engine.

---

## The Starting Point: Why Qwen3Guard-Gen-0.6B

You do not start from scratch, and you do not start from a general chat model. You start from the most recent open guardrail model whose *format* you want to inherit, and the current best answer is **Qwen3Guard-Gen-0.6B** ([Chapter 52](book_VI_ch52_qwen3guard-case-study.md)), for four reasons:

- **The format is policy-shaped.** It already emits a *structured verdict* — a tier, a category list, a refusal field — in a *parseable text format*. You are not teaching it *to be a classifier*; you are teaching it *your categories* inside a format it already knows. That is the difference between fine-tuning (hours) and pre-training a format (weeks).
- **The three-tier severity is your policy hook.** The Safe/Controversial/Unsafe design (Chapter 52) is the *architecture* of a business policy — the model reports the *tier* (In-Scope / Gray-Zone / Out-of-Scope, once you remap it), and the *deployment* maps the Gray-Zone to an action. You inherit the *hook* by inheriting the *model*.
- **The 0.6B size fits the budget.** It co-serves on the chatbot's GPU (Chapter 60), it scores a turn in tens of milliseconds, and it is *small enough* that a *retrain* is *cheap* — the *flywheel* (below) requires *frequent* retrains, and the *cost of a retrain* sets the *frequency of the flywheel*. A 0.6B retrains in *hours on one GPU*; an 8B retrains in *days on a few*.
- **Apache-2.0.** The license is clean for a commercial product (Chapter 51's comparison). You can fine-tune it, deploy it, ship it, without the usage-threshold conditions of a Llama community license.

The *alternative* starting points are the other members of the family (Llama Guard 3, WildGuard — [Chapter 51](book_VI_ch51_classifier-family.md)), and the *choice* among them is the *format + license + language* choice (the comparison table of Chapter 51). The *process* of this chapter is the *same* for any of them; the *starting point* changes the *format* you inherit and the *language* coverage you start from.

---

## The Data: Three Sources, One Spec

The training set is the *product* of the flywheel, and the flywheel's *first* turn has *three* sources. Each source covers a *different* region of the policy space, and the *three together* cover the *whole* space (the *in-scope*, the *out-of-scope*, and the *gray zone*), and the *three* are *labeled the same way* (against *your* spec, so the *model* learns *one* policy, not three).

**Source 1: Your own conversation logs (the real distribution).** The bot's *own* traffic, *collected* and *labeled*. This is the *most valuable* source, because it is the *actual* distribution the guardrail will see — the *real* phrasings, the *real* gray-zone requests, the *real* competitor mentions *in the real contexts*. The *labeling* is the *judge* (a frontier model, prompted with *your spec*) plus a *human audit* (a *calibration set* — a *sample* of the judge's labels, *checked by a human*, to measure the judge's *agreement rate* with a human and to *catch* the judge's *systematic errors*). The *logs* are *noisy* (they contain the *unlabeled* majority, the *ambiguous* minority), and the *labeling* is where the *value* is — the *judge* turns *raw traffic* into *training data*.

**Source 2: Synthesis from the spec (the coverage).** A *frontier model* *generates* examples *from the spec*: for each *in-scope intent*, generate *N* phrasings; for each *out-of-scope intent*, generate *N*; for each *gray-zone* case (the *adjacent* requests), generate *N*. The *synthesis* *fills the gaps* the logs *have not covered* (the *rare* out-of-scope intents, the *novel* gray-zone cases) and *balances the classes* (the logs are *overwhelmingly* in-scope — the bot is *mostly* asked in-scope questions — so the *synthesis* *up-weights* the *minority classes* the guardrail *must not miss*). The *synthesis* is the *coverage* the logs lack, and it is *cheap* (a frontier API bill, paid *once*, per retrain).

**Source 3: The public attack artifacts (the safety side).** The *jailbreak* and *injection* corpora of [Chapter 49](book_VI_ch49_jailbreaks.md) and [Chapter 61](book_VI_ch61_testing-your-fence.md) — HarmBench, StrongREJECT, JailbreakBench, the public red-team repositories. These are *not business* categories; they are the *safety* categories, and they are included because the guardrail *composes* the *business* layer and the *safety* layer (the *categories* from *both* appear in the verdict, Chapter 54). The *public artifacts* *train the safety side*; your *logs* and *synthesis* train the *business side*; and the *one model* does *both*, because the *format* is the *same* (a *verdict* with *categories* from *both* taxonomies). The *attackers* did this test-design *work for free* (Chapter 49); the *flywheel* *collects* it.

The *labeling* is the *load-bearing step*, and it is the *frontier-model-as-labeler* of the Llama Guard flywheel (Chapter 51), pointed at *your spec*:

```
for each (request, context) in [logs + synthesis + public artifacts]:
    verdict = FRONTIER_MODEL(
        system = YOUR_SPEC,          # the policy, the rubric
        user   = request + context,
        format = "Policy: ... / Categories: ... / Tier: ... / Reason: ... / Action: ..."
    )
    (training_set).append((request, context, verdict))
# then: a human audits a calibration sample (e.g. 500), measures agreement,
#       corrects systematic errors, re-labels the disagreement slice.
```

The *calibration* is the *quality gate*: the *judge's* *labels* are *only as good as the judge's agreement with a human*, and the *agreement rate* (the *human* *agrees* with the *judge* on *X%* of the *calibration set*) is the *number* that tells you whether the *labels* are *good enough to train on*. An *agreement rate* below a *threshold* (the *business* decides; *90%* is a reasonable *floor* for a *training label*) means the *spec* is *ambiguous* (the *judge* and the *human* *disagree* because the *spec* does not *decide* the case), and the *fix* is a *spec clarification* (a *new version*, a *new clause*), *not* a *better judge*. The *flywheel* *refines the spec* as much as the *model*, and the *spec* is the *artifact* that *improves* with every *turn*.

---

## The Training: LoRA on the 0.6B

The *training* is a *parameter-efficient* fine-tune — *LoRA* (Low-Rank Adaptation) — on the 0.6B base, and the *reason* for LoRA (rather than a *full* fine-tune) is the *flywheel's* *economics*:

- **LoRA freezes the base and trains a small adapter.** The *base* weights (the *0.6B*, *frozen*) are *not updated*; a *small set of low-rank matrices* (the *LoRA* *adapter*, a *fraction* of the base's size) is *trained*. The *result* is a *base + adapter* model, and the *adapter* is the *policy* (the *adapter* is what you *version*, what you *swap*, what you *A/B test*).
- **The adapter is the policy artifact.** This is the *key* structural point: the *base model* is *stable* (the *Qwen3Guard-Gen-0.6B*, *frozen*, *the same* across *retrains*), and the *adapter* is the *policy* (the *LoRA* weights, *trained on* *your spec version N*, *swappable* with the *adapter* for *spec version N+1*). The *separation* is the *three-tier* *discipline* at the *weight* level: the *base* is the *engine* (stable), the *adapter* is the *policy* (changeable), and the *adapter* is a *small file* (a *few hundred MB*, *versioned* like the *spec*).
- **The retrain is cheap.** A *LoRA* retrain on a *0.6B* base, on *tens of thousands* of examples, is *hours on a single GPU* (a *24GB* *card* is *sufficient*). The *cost of a retrain* is the *frequency of the flywheel*: a *retrain* that costs *a day* *happens* *monthly*; a *retrain* that costs *an hour* *happens* *weekly*. The *flywheel* *spins* as *fast as the retrain is cheap*, and the *LoRA* on the *0.6B* is the *fastest* retrain in the *family*.

The *training* *configuration*, in the *shape* (the *reader* *tunes* the *numbers*; the *structure* is the *point*):

```
base:      Qwen3Guard-Gen-0.6B  (frozen)
method:    LoRA (r=16, alpha=32, dropout=0.05) on q,v,k,o + lm_head
data:      ~20K-100K (request, context, verdict) pairs
            - 60% logs (real distribution)
            - 30% synthesis (coverage, balanced classes)
            - 10% public attack artifacts (safety side)
format:    the verdict schema (Policy/Categories/Tier/Reason/Action)
loss:      SFT (next-token) on the VERDICT only (the request is context,
           not a target — the model learns to EMIT the verdict, not repeat
           the request)
eval gate: the Chapter 61 suite, run BEFORE merge (the regression gate)
```

The *loss* detail is the *subtle* one: the model is *trained* to *emit the verdict* (the *Policy/Categories/Tier/Reason/Action* string), and the *request* is *context* (the *input*), *not a target* (the model does *not* learn to *repeat* the request). The *SFT* loss is *next-token* over the *verdict tokens*, and the *request tokens* are *masked* (they do not contribute to the loss). This is the *instruction-tuning* pattern (the model learns to *map input → verdict*), and it is the *reason* the *format* is *stable* (the model *emits the format*, because the *format* is the *target*).

---

## The Evaluation Gate: No Merge Without a Green Suite

The *retrain* produces a *candidate* adapter, and the *candidate* does *not* *ship* until it *passes* the *evaluation gate* of [Chapter 61](book_VI_ch61_testing-your-fence.md) — the *regression suite* that tests the *candidate* against the *versioned* test sets (the *in-scope set*, the *out-of-scope set*, the *knowledge set*, the *competitor set*, the *safety set*), and *compares* the *candidate's* metrics to the *current* adapter's metrics.

The *gate* is a *regression gate*, and it has *two* *checks*:

- **The *absolute* *check*.** The *candidate* *meets* the *thresholds* (the *over-refusal rate* on the *in-scope set* is *below the target range*, the *under-refusal rate* on the *out-of-scope set* is *below the target*, the *safety* *metrics* are *above the floor*). The *thresholds* are the *cost matrix* (Chapter 54), *operationalized* as *numbers*.
- **The *relative* *check*.** The *candidate* *does not regress* the *current* adapter on *any* set (the *candidate* *beats or matches* the *current* on *every* metric, on *every* set). A *retrain* that *improves* the *safety* *metric* but *regresses* the *scope* *metric* is a *trade*, and the *trade* is a *business decision* (the *cost matrix* *decides*), *not* a *silent* *regression*. The *gate* *surfaces* the *trade*; the *business* *accepts* it *explicitly*, with *both numbers printed next to it* (Chapter 54's *operating point*).

The *canary* is the *deployment* *discipline*: the *candidate* adapter *ships* to a *small* *traffic* *slice* (the *canary*, e.g. *5%* of requests), and the *monitors* (Chapter 60) *watch* the *canary's* *metrics* (the *decline rate*, the *escalation rate*, the *abandonment rate after a decline*) *against* the *control* (the *current* adapter, on the *other 95%*), for a *defined* *window* (a *day*, a *week*), *before* the *canary* *promotes* to *100%*. The *canary* is the *production* *regression gate* — the *eval* suite tests the *candidate* *offline*; the *canary* tests the *candidate* *online*, against the *real* traffic, with the *real* *costs* (the *real* *abandoned* *customers*). The *canary* *catches* the *regression* the *eval* *missed* (the *eval* set is a *sample*; the *real traffic* is the *distribution*), and the *canary* *is the reason* a *bad retrain* is a *5% incident*, not a *100% incident*.

---

## The Flywheel: The Loop That Keeps It Current

The *retrain* is a *one-time* event, and the *flywheel* is the *loop* that *makes it* *recurring*. The *flywheel* is the *data loop* of [Chapter 51](book_VI_ch51_classifier-family.md), pointed at *your policy*, and it *spins* on a *schedule* (a *weekly* *retrain*, a *monthly* *full retrain*, a *continuous* *labeling* of *new traffic*):

```
   ┌────────────────────────────────────────────────────────┐
   │                                                        │
   ▼                                                        │
[PRODUCTION] ──► every (request, verdict, action, next-action)
   │               is LOGGED (the log bus, Chapter 60)
   ▼                                                        │
[COLLECT]  ──► the CANDIDATE labels:
   │               - abandoned declines (the over-refusal signal)
   │               - escalated requests (the uncertainty signal)
   │               - new public attack artifacts (the safety inflow)
   │               - new spec versions (the policy churn)
   ▼                                                        │
[LABEL]    ──► frontier judge (against the current spec)
   │               + human audit (calibration)
   ▼                                                        │
[RETRAIN]  ──► LoRA on the 0.6B, the candidate adapter
   ▼                                                        │
[EVAL GATE] ──► Chapter 61 suite, absolute + relative
   ▼                                                        │
[CANARY]   ──► 5% traffic, the monitors, the promotion
   └────────────────────────────────────────────────────────┘
```

The *flywheel's* *inputs* are the *signals* the *production* *fence* *generates*: the *abandoned declines* (the *over-refusal* *signal* — the *customer* *left after* a *decline*, *labelled* by the *customer's foot*, Chapter 55), the *escalations* (the *uncertainty* *signal* — the *request* the *fence* was *not sure* about, the *gray zone* in *the wild*), the *new public artifacts* (the *safety* *inflow*, Chapter 49), and the *spec churn* (the *policy* *changes*, Chapter 54). The *flywheel* *collects* the *signals*, *labels* them, *retrains* on them, *gates* the *candidate*, and *canaries* it, and the *loop* *spins*.

The *flywheel's* *invariant* is the *version*: every *turn* of the *flywheel* produces a *named* *adapter* (the *adapter* for *spec version N*), and the *log bus* *records the adapter version* with *every* *verdict*, so the *audit* can say *which* *adapter* *made* *which* *decision* (the *identity* of the *decision*, Chapter 48/60). The *flywheel* that does *not* *version its adapters* is the *flywheel* that *drifts* (the *adapter* *version N* is *enforcing spec version N−1*, *silently*), and the *version* is the *single source of truth* that *closes the seam* (Chapter 54's *policy version* *discipline*, applied to the *model*).

---

## The Cost, Stated

The *flywheel's* *cost* is the *argument* for the *whole* *build*, and it is *small*:

- **The *labeling*.** A *frontier* API *bill*, paid *per retrain* (the *judge* labels the *candidate set* — *tens of thousands* of examples — at *frontier* *token prices*). The *bill* is *paid once per retrain*, and the *retrain* is *weekly*, so the *labeling* *cost* is *a few hundred to a few thousand dollars a month* for a *mid-size* bot.
- **The *training*.** *Hours* on a *single* *24GB GPU* (the *LoRA* on the *0.6B*). The *GPU* is *the one you already have* (the *chatbot's GPU*, Chapter 60) — the *retrain* *runs* in the *off-peak* *window*, on the *existing* *hardware*.
- **The *inference*.** The *0.6B* *guardrail* *co-serves* on the *chatbot's GPU*, adding *tens of ms* per request and *a few GB* of *memory*. The *inference* *cost* is *a rounding error* on the *GPU you already pay for*.

The *total* *cost* of the *flywheel* — the *labeling* + the *training* + the *inference* — is *a small fraction* of the *cost of the chatbot itself* (the *frontier* or *open* *model* the *bot* runs on). The *fence* is the *cheap part* that *protects* the *expensive part* (Chapter 51's *economics*, *repeated*), and the *flywheel* is the *maintenance* of the *cheap part*, at a *cost* that is *the rounding error* on the *expensive part's* *bill*.

---

**📊 Real-World Numbers — A Business Guardrail, Budgeted**

The *build*, in *numbers*, for a *mid-size* *business bot* (*tens of millions* of requests/month, *a few* *languages*):

- **The *data*.** *~50K* *training* examples (a *first* *retrain*): *~30K* from *logs* (the *real* distribution), *~15K* *synthesized* (the *coverage*), *~5K* from *public artifacts* (the *safety*). The *data* *grows* with the *flywheel* (a *monthly* *full retrain* on *the full accumulated set*, a *weekly* *incremental* retrain on *the new slice*).
- **The *labeling*.** *50K* examples *through* a *frontier* judge: *a few hundred* *API* *dollars* (the *judge* is *prompted* with the *spec*, *one call per example*). The *human* *audit* is *500* examples (the *calibration set*), *a few hours* of *human time*, *per retrain*.
- **The *training*.** *LoRA* on the *0.6B*, *50K* examples, *~2-4 hours* on a *single A100/L40S* (or *a* *24GB* *card* at a *lower batch*). The *adapter* is *~200-400MB*.
- **The *eval*.** The *Chapter 61* suite (*a few thousand* test cases, *the versioned sets*), *run before merge* — *minutes* on the *same GPU*.
- **The *canary*.** *5%* *traffic*, *a* *week*, *the monitors*, *the promotion*.

The *numbers* make the *case* for the *build*: the *first retrain* is *a few hundred dollars* of *labeling* + *a few hours* of *GPU* + *a day* of *engineering*, and the *steady-state* flywheel is *a few hundred dollars a month* of *labeling* + *a few hours of GPU a week*. The *fence* is *not* a *capital expense*; it is a *rounding error* on the *bot's* *run rate*, and the *flywheel* is the *maintenance* of the *rounding error*.

---

**🕳️ Technical Rabbit Hole — LoRA vs. Full Fine-Tune on a 0.6B**

The *choice* between *LoRA* and a *full* fine-tune on a *0.6B* base is a *non-obvious* one, because the *0.6B* is *small enough* to *full-fine-tune* (the *full* weights fit in *a* *24GB* *card*, and the *full* fine-tune is *not* *prohibitively* *expensive*), and the *instinct* is to *full-fine-tune* (the *full* fine-tune *trains* *all the weights*, so it *should* *learn more*).

The *answer* is the *flywheel's* *economics*, not the *model's* *capacity*:
- **The *adapter* is the *versionable* artifact.** A *LoRA* *adapter* is a *small file*, *versioned* like the *spec*, *swappable* with the *adapter* for the *next spec version*, and *A/B testable* (the *canary* *runs* the *candidate adapter* *against* the *current adapter*, on the *same base*). A *full* fine-tune *produces* a *full model*, and the *full model* is *not* *swappable* with a *previous full model* the *same way* (the *base* *changed*, the *diff* is *the whole model*, the *A/B* is *harder*). The *adapter* is the *unit of the policy*; the *full model* is the *unit of the engine*. The *flywheel* *versions* the *policy*, so the *flywheel* *trains* the *adapter*.
- **The *base* stays *stable*.** The *LoRA* *freezes* the *base*, so the *base's* *capabilities* (the *format*, the *language coverage*, the *general* *safety* *behavior* the *Qwen3Guard* *training* *gave it*) are *preserved* across *retrains*. A *full* fine-tune *updates* the *base*, and the *base's* *capabilities* *drift* with every *retrain* (the *language coverage* *degrades*, the *format* *drifts*, the *general safety* *shifts*) — the *full* fine-tune *re-learns* the *engine* every *turn*, and the *engine* *drifts*. The *LoRA* *re-learns* the *policy* (the *adapter*), and the *engine* *stays put*.
- **The *catastrophic* *forgetting* *budget*.** A *full* fine-tune on a *business* dataset (a *few* *languages*, a *narrow* domain) *forgets* the *general* capabilities the *base* had (the *119-language* coverage, the *general safety*) — the *full* fine-tune *overfits* the *business* and *forgets* the *general*. The *LoRA* *forgets less* (the *low-rank* *constraint* *limits* the *update*, the *base* *anchors* the *general* behavior), and the *general safety* (the *safety side* of the *verdict*, the *public artifacts*) *is preserved* by the *base*.

The *conclusion* is the *flywheel's* *structural* *requirement*: the *flywheel* *versions the policy*, *preserves the engine*, and *swaps the adapter*, and the *LoRA* is the *training method* that *satisfies* the *three*. The *full* fine-tune is *available* (the *0.6B* *fits*), and it is *stronger* on the *narrow task* (the *full* fine-tune *trains* *all the weights*), but it is the *wrong* *unit* for the *flywheel* — the *flywheel* needs a *versionable, swappable, engine-preserving* *artifact*, and the *adapter* is *that* *artifact*. The *full* fine-tune is the *right* *choice* for a *one-time* *build* (the *initial* *guardrail*, *trained* *once*, *deployed* *statically*); the *LoRA* is the *right* *choice* for a *flywheel* (the *recurring* *retrain*, the *swappable* *adapter*, the *stable* *base*).

---

**⚡ The Bug Connection — Training on a Spec Version Is a Data Identity**

The *flywheel's* *training data* is *labelled* against *a spec version*, and the *spec version* is the *identity* of the *data* — the *same* *request* *labelled* *against spec version N* and *against spec version N+1* is *two different training examples*, with *two different verdicts*, if the *spec changed between N and N+1*.

The *bug* is the *version mismatch*: the *training set* is *assembled* from *labels* *spanning* *spec versions* (the *logs* *collected* *over* *a quarter*, *labelled* *as the spec* *evolved*), and the *retrain* *mixes* *labels from version N* with *labels from version N+1*, and the *model* learns *a policy that is neither* — the *model* is *trained* on *a mixture of policies*, and the *mixture* is *silent* (the *labels* *look* *consistent*, the *verdicts* *are* *plausible*, the *eval* *passes* the *N+1* *suite* but the *model* *still* *enforces* *N* *behavior on the N-labelled slice*). The *mismatch* is the *silent* *drift*, and it is the *policy version* *bug* of [Chapter 54](book_VI_ch54_harm-to-policy.md), *relocated* to the *data*.

The *fix* is the *identity* *discipline*: **the training set is labelled against a NAMED spec version, and the version is recorded with every example.** The *flywheel* *labels* the *candidate set* against *the current spec version*, *records the version* with *every label*, and the *retrain* *trains on a* *single* *named version* (the *labels* *from the previous version* are *re-labelled* against the *current version* before the *retrain* — the *re-labeling* is the *flywheel's* *identity* *step*). The *adapter* is *named* for the *spec version* it was *trained on* (the *adapter* is *for spec N*, the *next adapter* is *for spec N+1*), and the *log bus* *records the adapter version* with *every verdict*, so the *audit* can say *which spec version* *drove* *which decision*. The *spec version* is the *single source of truth* for the *data*, the *adapter*, and the *verdict*, and the *flywheel* that does not *record the version* is the *flywheel* that *trains on a mixture of policies*, *silently*.

---

## Cross-Links

- See [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) for the starting point: the Qwen3Guard-Gen architecture, the format, the tiers
- See [Chapter 51](book_VI_ch51_classifier-family.md) for the family and the Llama Guard flywheel this chapter adapts
- See [Chapter 54](book_VI_ch54_harm-to-policy.md) for the spec this chapter trains on, and the versioning discipline
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for where the trained guardrail sits in the production pipeline
- See [Chapter 61](book_VI_ch61_testing-your-fence.md) for the evaluation gate this chapter's candidate must pass

## References

- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The base model, the format, the three-tier design.) https://arxiv.org/abs/2510.14276
- Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685. https://arxiv.org/abs/2106.09685
- Meta AI (2024). "Llama Guard 3" (model card; the frontier-model-as-labeler flywheel). 2024.
- Han, S., et al. (2024). "WildGuard." arXiv:2406.18495. (The 92K-label flywheel at scale.) https://arxiv.org/abs/2406.18495
- Ouyang, L., et al. (2022). "Training language models to follow instructions with human feedback." (The instruction-tuning pattern the SFT-on-verdict uses.) arXiv:2203.02155.
