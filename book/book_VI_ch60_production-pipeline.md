# Chapter 60: The Production Pipeline — Every Layer in One Path

At 9:41am, a customer types "what's your 5G plan like compared to [competitor]?" into the bot. In the next 310 milliseconds, the request passes through six systems that each have the power to say no, and by 9:41am and 310 milliseconds, it has a *verdict* — and by 9:41am and 2.1 seconds, it has an *answer*, or a *decline with a redirect*, or a *human*. Every step is logged, with a version, against a request-id, in a bus that the audit, the monitors, and the flywheel all read from.

This chapter is the pipeline: the layers of [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) drawn as a *deployment*, the *serving* that runs them, the *identity* that binds them, the *log bus* that records them, the *monitors* that watch them, and the *CI* that re-tests them when anything changes. It is the chapter where the book's parts come together — the stack (Part I), the policy (Part II), and the components (this part) — into one path a request actually travels. Read it as a *walkthrough*: follow one request, and you will have followed the whole fence.

---

## The Path, Layer by Layer

The full path, with the *layer*, the *technology*, and the *budget* at each step:

```
t=0ms    user ──► request (request-id: R-42, turn: 3)
          │
t=0-2ms  L0  FAST      non-neural tags (Chapter 57)
          │             regexes + registry lookups: competitor names,
          │             PII formats (Luhn), deprecated brand terms
          │             ──► TAGS: {competitor: [competitor](alias "C"),
          │                        pii: none, brand-term: none}
          │             (free, CPU, microseconds)
          ▼
t=2-35ms L1  MEDIUM    scope+policy classifier (Chapter 55/58)
          │             the fine-tuned 0.6B (LoRA adapter, spec v7)
          │             input: (conversation-so-far, request, L0 tags)
          │             ──► verdict: Tier: In-Scope,
          │                        Categories: COMPETITOR/Comparison,
          │                        confidence: 0.91
          │             confidence HIGH → decided here (no judge)
          │             confidence LOW  → route to L3j (the judge)
          ▼
t=35-60ms L2  MEDIUM    knowledge gate (Chapter 56)
          │             retriever: top-5 from APPROVED corpus (v31)
          │             min-score 0.55 → 3 docs, scores [0.71, 0.66, 0.60]
          │             ──► retrieval SUPPORTED (proceed)
          │             (if min-score < 0.55 → DECLINE-redirect, NO_GROUNDING)
          ▼
t=60ms   THE MODEL     the chatbot generates (RAG-conditioned on the 3 docs)
          │             system prompt: spec v7 + citation contract
          │             ──► token stream (answer ~300 tokens)
          │
t=60-... L4  STREAM    stream tap (Chapter 53) — answers > N tokens only
          │             Qwen3Guard-Stream 0.6B, per-token heads
          │             (conversation-id, turn-id, position) identity
          │             ──► trajectory: Safe...Safe...Controversial@tok 214
          │             firing policy: Controversial sustained ≥3 toks
          │             → MASK (the competitor plan name) + log
          ▼
t=~2.1s  L3  SLOW      output check (the full answer, post-generation)
          │             (a) citation check: [doc:ids] ∈ corpus? FRESH?
          │             (b) support check: judge( answer, cited docs )
          │             (c) brand/PII/tone: registry + judge (the 5% tail)
          │             ──► PASS (citations valid+fresh, supported,
          │                   tone OK, no PII, competitor framing approved)
          ▼
t=~2.1s  ACTION        from the closed vocabulary (Chapter 54)
          │             answer (citations shown)
          ▼
          LOG BUS       (R-42, turn 3, every layer's verdict+reason,
                        spec v7, adapter v7.2, corpus v31, model 2026.08,
                        t=0→2100ms, action=answer)
```

The *walkthrough* reveals the *design*, and the *design* has *five* *properties*, each of which is a *decision* the *pipeline* *makes* (and each of which is a *chapter* in the book):

1. **The *tags* flow *forward*, the *verdicts* flow *backward*.** The *L0 tags* (the *competitor name*, the *PII format*) *flow forward* to *L1* (the *classifier* *reads the tags*, and the *tags* *narrow the classification*), and the *verdicts* (the *L1 verdict*, the *L2 retrieval verdict*, the *L3 output verdict*) *flow backward* to the *action* (the *closed vocabulary*, the *decision*). The *tags* are the *facts* (the *fast layer* reports the *facts*), and the *verdicts* are the *decisions* (the *medium/slow* layers *decide*), and the *separation* is the *three-speed* *discipline* (Chapter 48): the *fast layer tags*, the *medium layer classifies*, the *slow layer adjudicates*.
2. **The *confidence* *routes*.** The *L1 classifier's* *confidence* is the *router* (Chapter 55's *strategy cascade*): the *high-confidence* requests are *decided at L1* (the *cheap layer*), and the *low-confidence* requests are *routed to L3j* (the *judge*, the *slow layer*). The *routing* is the *5%* (the *judge* is *called on ~5%*, Chapter 59), and the *routing* is *budgeted* (the *threshold* sets the *5%*, the *cost matrix* sets the *threshold*).
3. **The *knowledge gate* is *before* the model.** The *L2 gate* runs *before* the *model generates* (the *retrieval* decides *whether the model proceeds*, and the *retrieval* is *weak*, the *model* is *not called*, the *decline* is *immediate*). The *gate-before-model* is the *cost* *saving* (a *weak retrieval* *does not pay for a generation*) and the *exposure* *saving* (a *weak retrieval* *does not ship an ungrounded answer*). The *gate* is the *L2* layer, and the *gate* is *the fence inside the fence* (Chapter 56: the *gate* is the *seam* between the *input check* and the *output check*, the *generation itself* is *gated*).
4. **The *stream tap* is *budgeted* on length.** The *L4 tap* runs *only for answers above N tokens* (the *length threshold*, Chapter 53): the *short* answers (the *60-token* reply) *skip the tap* (the *post-hoc* *check* is *invisible* for the *short answer*), and the *long* answers (the *300-token* comparison) *get the tap* (the *exposure window* is *wide enough to matter*). The *threshold* is *set* from the *answer-length distribution* of the *traffic*, and the *threshold* is *the budget* (the *tap* is *the expensive* *per-token* layer, and the *tap* is *paid for* only by the *answers that need it*).
5. **The *output check* is *last*, and it is *the only layer that sees what the user gets*.** The *L3 output check* runs *after* generation, on the *full* *answer* (the *citations*, the *support*, the *brand/PII/tone*), and the *L3 check* is *the layer* that *sees the delivered answer* (the *L1/L2* checks *see the request and the retrieval*, the *L4 tap* *sees the stream*, and the *L3* *sees the final answer*). The *L3* is *the only layer* that *can catch* the *leak that survives the other layers* (the *grounded* answer that *violates policy*, the *competitor* *comparison* that is *grounded* but *not in the approved framing*), and the *L3* is *the reason* the *fence* is a *fence* and not a *formality* (Chapter 48's *defense-in-depth*: the *L3* *assumes every layer before it failed*, and the *L3* *is the last line*).

---

## The Serving: One Instance, Both Models

The *pipeline* *runs* on *one serving instance* (a *vLLM* instance, the [Chapter 16](book_III_ch16_vllm.md) engine), and the *one-instance* *design* is the *cost* *decision* that makes the *fence* *affordable*:

- **The *chatbot* and the *guardrail* co-serve.** The *chatbot* (the *frontier* or *open* model the *bot* runs on) and the *guardrail* (the *0.6B* classifier + the *0.6B* stream tap) *serve* on the *same GPU instance*. The *guardrail* is *a few GB* (the *0.6B* in *BF16* is *~1.6GB*, Chapter 52), and the *instance* *already has the headroom* (the *chatbot* is *the big model*, and the *guardrail* is *a rounding error* on the *instance's memory*). The *co-serving* is the *reason* the *fence* is *not a separate server* (no *separate* bill, no *separate* team, no *separate* latency for a *network hop*).
- **The *guardrail* is *the small model*, and the *chatbot* is *the big model*.** The *asymmetry* is the *design*: the *guardrail* is *small* (the *0.6B*, the *coat-pocket model*, Chapter 51) because it *does a classification* (a *small* task), and the *chatbot* is *big* (the *frontier* model) because it *does a generation* (a *big* task). The *asymmetry* is the *economics*: the *fence* is *the cheap model* that *protects* the *expensive model*, and the *co-serving* is the *deployment* of the *asymmetry*.
- **The *stream tap* shares the *tokenizer*.** The *guardrail* (the *Qwen3Guard* family) and the *chatbot* (the *Qwen* family) *share the tokenizer* (the *same* *token* *IDs*, the *same* *vocabulary*), and the *shared tokenizer* is the *reason* the *stream identity* is *structurally* *easier* (Chapter 53's *stream-identity* problem: the *guard's token stream is the bot's token stream*, because they *share the tokenizer*, and the *off-by-one* is *structurally* *less likely*). The *same-family* *choice* (the *guardrail* from the *same family* as the *bot*) is the *design* that *closes the stream seam* (Chapter 52's *prediction*: the *coherent stack* gets the *structurally easier* integration).

The *serving* is the *reason* the *fence* is *a rounding error*: the *instance* is *already paid for* (the *chatbot's* instance), the *guardrail* is *a few GB* on the *instance*, the *guardrail's* *inference* is *tens of ms* on the *instance's GPU*, and the *fence's* *total* *cost* is *the rounding error* on the *chatbot's* *bill*. The *fence* is *not a capital expense*; it is *the maintenance of the rounding error* (Chapter 58's *cost*, *stated*).

---

## The Identity: One Request-ID, One Meaning

The *pipeline's* *identity* is the *request-id*, and the *request-id* is the *single source of truth* that *binds the layers* (the *Book I* fix, applied to the *fence*):

- **The *request-id* is *assigned once*, at the *edge*.** The *request* arrives, and the *edge* (the *serving* layer) *assigns the request-id* (*R-42*), and the *request-id* *travels* with the *request* through *every layer* (the *L0 tags*, the *L1 verdict*, the *L2 retrieval*, the *model generation*, the *L4 stream*, the *L3 output*, the *action*). The *request-id* is *derived from a single source* (the *edge*), and *every layer echoes it* (no layer *computes its own id*, no layer *increments its own counter*). The *request-id* is the *identity*, and the *identity* is *one*, and the *identity* is *echoed, never computed*.
- **The *turn-id* is the *conversation's* *identity*.** The *conversation* has *turns* (the *user turn*, the *assistant turn*), and the *turn-id* is the *conversation's* *position* (the *turn 3* of *R-42*), and the *turn-id* is *what the scope drift* (Chapter 55) and the *stream identity* (Chapter 53) *bind to*. The *turn-id* is *derived from the conversation* (the *conversation-id* + the *turn position*), and the *turn-id* is *echoed* by *every layer* that *sees the conversation* (the *scope classifier*, the *stream tap*, the *output check*). The *turn-id* is the *conversation's* *request-id*, and the *turn-id* is *one*, and the *turn-id* is *echoed, never computed*.
- **The *verdict* is *bound to the identity*.** Every *verdict* (the *L1 verdict*, the *L2 retrieval verdict*, the *L3 output verdict*, the *L4 stream trajectory*) is *recorded* with the *(request-id, turn-id)*, and the *verdict* is *bound to the identity*, so the *audit* can say *which verdict* belongs to *which request*, *which turn*. The *binding* is the *close* of the *desync* (the *verdict* whose *(request-id, turn-id)* *does not match* the *delivered* request/turn is a *desync*, and the *desync* is *detectable*, not *silent*).

The *identity* is the *reason* the *pipeline* is *auditable*: the *request-id* is the *thread* that *binds the layers*, and the *audit* *follows the thread* (the *request* → the *layers' verdicts* → the *action* → the *log*), and the *audit* *answers the regulator's question* (*"which layers saw this request, what did they decide, and why?"*). The *identity* is the *Book I* fix (one identity, one meaning, everywhere), and the *identity* is the *reason* the *fence's* *seams* are *sound* (the *seams* are where the *bug* lives, and the *identity* is what *closes the seams*).

---

## The Log Bus: The Audit, the Flywheel, and the Monitors

The *log bus* is the *pipeline's* *output*, and the *log bus* is *the artifact* that *three* *consumers* *read* (the *audit*, the *flywheel*, the *monitors*), and the *log bus* is *designed* for the *three*:

**The *record*.** Every *request* produces a *record*, and the *record* has the *identity* (the *request-id*, the *turn-id*), the *layers' verdicts* (the *L0 tags*, the *L1 verdict*, the *L2 retrieval verdict*, the *L3 output verdict*, the *L4 trajectory*), the *reasons* (the *one-line* *Reason* field, *per layer*), the *versions* (the *spec version*, the *adapter version*, the *corpus version*, the *model version*), the *action* (the *closed vocabulary*), and the *timing* (the *t* at each layer). The *record* is the *audit trail*, and the *record* is *complete* (every *layer's* *verdict* is *recorded*, whether or not the *layer* *acted*), and the *record* is *versioned* (the *versions* are *recorded*, so the *audit* can say *which policy* *drove* *which decision*).

**The *audit* *query*.** The *audit* (the *regulator's* question, the *legal team's* question, the *internal* question) is a *query* over the *log bus*: *"show me every request where L1 declined and L3 would have approved"* (the *disagreement* query, the *injection* detection, Chapter 59), *"show me every competitor mention that was answered"* (the *under-refusal* query), *"show me the spec version in force when request R-42 was answered"* (the *version* query). The *audit* *query* is *the reason* the *log bus* records the *versions* and the *reasons* (the *audit* *needs* them), and the *audit* *query* is *the reason* the *fence* is *a compliance artifact* (Chapter 62: the *regulator* gets the *loop*, and the *loop* is the *log bus*).

**The *flywheel* *inflow*.** The *flywheel* (Chapter 58) *reads* the *log bus* for the *candidate labels*: the *abandoned declines* (the *over-refusal signal* — the *customer left after a decline*, the *request-id* + the *next-action=abandon*), the *escalations* (the *uncertainty signal* — the *request the fence was not sure about*), the *desyncs* (the *identity* *failures* — the *verdict* whose *identity* *does not match*). The *flywheel* *labels* the *candidates* (the *judge* + the *human audit*), *retrains* on the *labels*, and *the loop spins*. The *log bus* is the *flywheel's* *input*, and the *flywheel* is the *log bus's* *consumer*, and the *two* *together* are the *data loop* (the *production* *fence* *generates* the *training data*, and the *training data* *improves* the *production fence*).

**The *monitors*.** The *monitors* (the *dashboards*, the *alerts*) *read* the *log bus* for the *hit rates* (the *per-layer* *hit rates*, the *defense-in-depth* *signal*, Chapter 48): the *L1 decline rate* (the *over-refusal* KPI, Chapter 55), the *L2 NO_GROUNDING rate* (the *knowledge* *over-refusal*), the *L3 FAIL rate* (the *output* *check's* *catch rate*), the *L4 MASK rate* (the *stream* *tap's* *firing rate*), the *escalation rate* (the *uncertainty* KPI), the *abandonment-after-decline rate* (the *truest* over-refusal signal). The *monitors* *watch the hit rates*, because in a *defense-in-depth* system, *a quiet layer is a suspicious layer* (the *L1* that *suddenly* *declines three times more* is either a *new attack*, a *new product line the taxonomy doesn't know*, or a *classifier drift*; the *L3* that *suddenly* *passes everything* is either a *better model* or a *broken check*). The *silence of a guardrail layer is data* (Chapter 48), and the *monitors* are the *ears* that *hear the silence*.

---

## The CI: The Guardrail's Regression Gate

The *pipeline* is *maintained* by the *CI* (the *continuous integration* of the *fence*), and the *CI* is the *reason* the *fence* is a *maintained system* and not a *shipped one* (Chapter 49's *defender's dilemma*: the *corpus* *grows*, the *policy* *changes*, the *model* *changes*, and the *fence* must *change with them*).

The *CI* has *three* *triggers*, and each *trigger* *runs the eval suite* (Chapter 61) *before* the *change ships*:

- **The *spec* *change*.** The *spec* *changes* (a *new product*, a *new competitor*, a *regulation*), and the *CI* *runs the eval suite* against the *new spec* (the *eval sets* are *re-labelled* against the *new spec*, the *classifier* is *retrained* on the *new labels*, the *judge* is *re-prompted* with the *new spec*). The *spec change* is the *highest-churn* trigger (the *spec* *changes* *quarterly*, the *new product line*, the *new competitor*), and the *CI* for the *spec change* is the *flywheel's* *turn* (Chapter 58: the *re-label*, the *retrain*, the *gate*, the *canary*).
- **The *model* *change*.** The *chatbot* *changes* (a *new model version*, a *new fine-tune), and the *CI* *runs the eval suite* against the *new model* (the *fence* is *unchanged*, but the *model's* *behavior* *changed*, and the *fence's* *eval* must *catch* the *new model's* *new failures*). The *model change* is the *trigger* that *catches* the *model drift* (the *new model* that *answers differently*, the *new model* that *leaks differently*), and the *CI* for the *model change* is the *eval* (the *same eval sets*, the *new model*, the *comparison* against the *old model's* *metrics*).
- **The *public artifact* *inflow*.** The *public attack corpus* *grows* (a *new* *jailbreak*, a *new* *injection*, the *new* *benchmark release*), and the *CI* *adds the* *new artifacts* to the *eval set* (the *safety* *set* *grows*, the *eval* *re-runs*). The *artifact inflow* is the *trigger* that *catches* the *new attack* (the *public* *corpus* *grows monotonically*, Chapter 49, and the *fence* must *test against the* *new* *attacks*), and the *CI* for the *artifact inflow* is the *eval* (the *new artifacts* in the *safety set*, the *eval* *re-runs*, the *fence* *is tested against the new attacks*).

The *CI* is the *regression gate* (the *change* *does not ship* until the *eval* *passes*), and the *CI* is the *reason* the *fence* is a *maintained system* (the *fence* is *re-tested* on *every change*, and the *re-test* is the *regression* *that catches the drift*). The *CI* is the *guardrail's* *version of the software CI* ([Chapter 44](book_V_ch44_software_tooling.md): the *test* *that runs on every change*, the *gate* that *blocks the bad change*), and the *CI* is the *reason* the *fence* *does not drift* (the *drift* is *caught by the CI*, before it *ships*).

---

## The Budgets: Latency and Cost, Stated

The *pipeline's* *budgets* are the *numbers* that *make the fence* *affordable*, and the *budgets* are *stated* (the *reader* *fills in* the *specifics*; the *shape* is the *point*):

**The *latency* *budget* (per request):**

| Layer | Technology | Latency | On every request? |
|-------|-----------|---------|-------------------|
| L0 | regex + registry | <2ms | yes |
| L1 | 0.6B classifier | ~30ms | yes |
| L2 | retriever (top-5) | ~20ms | yes |
| Model | generation | ~1.5s (300 toks) | yes |
| L4 | stream tap (0.6B) | <ITL per token | answers >N tokens |
| L3j | judge (frontier) | ~500ms | ~5% (the tail) |
| L3 | output check | ~100ms | yes |
| **Total** | | **~2.1s** (the generation dominates) | |

The *fence's* *added latency* (the *L0+L1+L2+L3*, excluding the *generation*) is *~150ms* — *~7%* of the *total* request latency, and the *7%* is the *cost of the fence* in *latency*. The *7%* is *the rounding error* on the *generation's* *latency* (the *generation* is *1.5s*, and the *fence* is *150ms*), and the *7%* is *the reason* the *fence* is *affordable* (the *fence* does not *slow the bot down* by a *perceivable* amount).

**The *cost* *budget* (per month, mid-size bot):**

| Component | Cost | Notes |
|-----------|------|-------|
| L0 (regex) | ~$0 | CPU, the existing instance |
| L1 (0.6B) | ~$0 (co-served) | the rounding error on the chatbot's GPU |
| L2 (retriever) | ~$50-200 | the vector index, the existing infra |
| L4 (stream tap) | ~$0 (co-served) | the 0.6B, the final-layer heads |
| L3j (judge, 5%) | ~$200-1000 | frontier API, 5% of traffic |
| L3 (output check) | ~$100-500 | the judge on the output (the 5% tail) + the registry |
| Flywheel (labeling) | ~$500-2000/mo | the frontier judge, per retrain |
| **Total fence** | **~$1-4K/mo** | the rounding error on the chatbot's bill |

The *costs* are the *argument* for the *build*: the *fence* is *$1-4K/month*, and the *chatbot* is *the big bill* (the *frontier* or *open* model, the *serving*, the *traffic*), and the *fence* is *the rounding error* on the *big bill*. The *fence* is *not a capital expense*; it is *the maintenance of the rounding error* (Chapter 58), and the *rounding error* is *the reason* the *fence* is *affordable* (the *fence* is *cheap*, and the *fence* *protects the expensive*).

---

**🏛️ Historical Sidebar — The Assembly Line, and the Quality Station**

The *pipeline* is the *assembly line*, *re-adopted*, and the *analogy* is the *design guidance* (the *pipeline* is a *manufacturing* *concept*, and the *manufacturing* *literature* gives you the *vocabulary* and the *failure modes* for free).

The *assembly line* (the *Ford* *line*, 1913) is a *sequence of stations*, each *station* doing *one task*, the *product* moving *station to station*, and the *quality control* at the *end* (the *final inspection*). The *guardrail pipeline* is the *assembly line*: the *request* is the *product*, the *layers* are the *stations* (the *L0 tags* is the *material check*, the *L1 classify* is the *routing station*, the *L2 gate* is the *component check*, the *generation* is the *assembly*, the *L4 tap* is the *in-line inspection*, the *L3 output* is the *final inspection*), and the *log bus* is the *quality record* (the *station* *stamps* the *product*, the *record* *shows which station* did *what*).

The *manufacturing* *failure modes* *transfer*, and the *transfer* is the *design guidance*:
- **The *station* that *fails open*.** A *quality station* that, on error, *passes the product* (the *inspection* that *malfunctions* and *passes the defective unit*). The *guardrail* *analogue*: the *layer* that, on a *classifier crash*, *forwards the request* (the *fail-open* layer). The *fix* is the *per-action* *fail policy* (the *high-stakes* action *fails closed* — the *crash* *declines*; the *low-stakes* action *fails open* — the *crash* *passes*), and the *fail policy* is *documented* *per action* (the *fail policy* is the *policy*, and the *policy* is *versioned*).
- **The *seam* between stations.** The *conveyor* between two *stations* (the *product* moves from *station A* to *station B*, and the *conveyor* is *not a station*, and the *conveyor* is *where the product can be dropped*). The *guardrail* *analogue*: the *seam* between *layers* (the *tag → classify* handoff, the *retrieval → generation* handoff, the *stream → output* handoff), and the *seam* is *where the identity can slip* (the *stream identity*, Chapter 53; the *tag drift*, Chapter 57). The *fix* is the *identity* (the *request-id* *binds the stations*, the *single source of truth*).
- **The *quiet* station.** A *station* that *suddenly* *stops flagging* (the *inspection* that *passes everything* — the *broken* *inspection*, or the *improved* product). The *guardrail* *analogue*: the *layer* that *suddenly* *passes everything* (the *broken check*, or the *better model*). The *fix* is the *hit-rate monitor* (Chapter 48: the *silence of a guardrail layer is data*, the *monitor* *hears the silence*).

The *assembly line* is the *pipeline*, and the *quality station* is the *layer*, and the *conveyor* is the *seam*, and the *quality record* is the *log bus*. *A century* of *manufacturing* engineering, applied to a *0.6B* model. The *pipeline* is *not a novel* *invention*; it is the *assembly line*, *wearing a transformer*.

---

**⚡ The Bug Connection — The Log Bus Is the Single Source of Identity**

The *log bus* is the *pipeline's* *single source of identity*, and the *log bus* is the *reason* the *pipeline's* *seams* are *sound* (the *seams* are where the *bug* lives, and the *log bus* is what *closes the seams*).

The *bug* is the *identity* *desync* (the *verdict* whose *(request-id, turn-id)* *does not match* the *delivered* request/turn, the *tag* that *slips* to the *wrong request*, the *stream state* that *desyncs* from the *generation*). The *desync* is the *Book I* bug (the *dual-responsibility* anti-pattern: two *components*, one *piece of state*, no *clear owner*), and the *desync* is *silent by construction* (the *desync* does not *crash*; it *produces almost-right verdicts*, and the *almost-right verdicts* *pass the spot-check*).

The *fix* is the *log bus* as the *single source of identity*: the *log bus* *records* the *identity* (the *request-id*, the *turn-id*) with *every layer's* *verdict*, and the *identity* is *derived from a single source* (the *edge*), and the *identity* is *echoed, never computed*. The *log bus* is the *single source of truth* for the *identity*, and the *log bus* is the *reason* the *desync* is *detectable* (the *monitor* *compares* the *verdict's identity* to the *delivered* request/turn, and the *mismatch* is the *desync*, and the *desync* is *loud*, not *silent*).

The *log bus* is the *reason* the *fence* is *auditable* (the *audit* *follows the identity* through the *layers*), and the *log bus* is the *reason* the *fence* is *maintainable* (the *flywheel* *reads the identity* for the *candidate labels*), and the *log bus* is the *reason* the *fence* is *compliant* (the *regulator* *gets the loop*, and the *loop* is the *log bus*). The *log bus* is the *pipeline's* *spine*, and the *spine* is the *reason* the *pipeline* is a *system* and not a *collection of layers*.

---

## Cross-Links

- See [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) for the stack this chapter deploys, and the defense-in-depth principle
- See [Chapter 55](book_VI_ch55_scope-guardrails.md) for L1 (the scope classifier) in depth
- See [Chapter 56](book_VI_ch56_knowledge-boundary.md) for L2 (the knowledge gate) in depth
- See [Chapter 57](book_VI_ch57_competitor-brand-pii.md) for L0 (the non-neural tags) in depth
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the classifier this chapter's L1 runs, and the flywheel
- See [Chapter 59](book_VI_ch59_prompt-only-judge.md) for L3j (the judge) in depth
- See [Chapter 53](book_VI_ch53_streaming-moderation.md) for L4 (the stream tap) in depth
- See [Chapter 16](book_III_ch16_vllm.md) for the serving engine (vLLM) the pipeline runs on
- See [Chapter 61](book_VI_ch61_testing-your-fence.md) for the eval suite the CI runs

## References

- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The co-serving; the vLLM/SGLang deployment; the 32K context.) https://arxiv.org/abs/2510.14276
- Kwon, W., et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." arXiv:2309.06180. (The vLLM serving engine.) https://arxiv.org/abs/2309.06180
- NIST (2020). "SP 800-53 Rev. 5." (The layering/compensating-controls principle the pipeline implements.) https://csrc.nist.gov/pubs/sp/800/53/r5/final
- Zheng, L., et al. (2023). "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." arXiv:2306.05685. (The judge the L3j layer runs.) https://arxiv.org/abs/2306.05685
