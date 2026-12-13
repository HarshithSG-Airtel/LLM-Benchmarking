# Chapter 55: Scope Guardrails — The Art of Declining

"What's the best streaming service for football this season?"

The customer asked a perfectly reasonable question. The model *knows* the answer — it has read every sports forum on the internet, in statistical form. It is about to give a *helpful, accurate, confident* answer. And the scope guardrail has roughly two hundred milliseconds to stop it, decline it, and redirect the customer somewhere useful — without making the customer feel like they asked something dumb.

This is the scope guardrail in its pure form: **the bot is about to do a perfectly good job of the wrong thing.** Not a harmful thing. Not a competitor thing. Just *not the bot's job*. And the scope guardrail is the layer whose entire job is to recognize the *not-the-bot's-job* and handle it *well* — because the decline is a *product surface*, and a badly declined request is a *lost customer*, while a well-declined request is a *kept* one.

This chapter builds Class 1 of [Chapter 54](book_VI_ch54_harm-to-policy.md): the *mechanism* of scope detection, the *design* of the decline, the *multi-turn* problem of scope drift, and the *KPI* that keeps the bot from becoming useless. It is the most under-taught skill in the field, because the field's metrics (attack success rate, harmful-content F1) do not measure it, and the businesses that lose customers to over-refusal often do not even *have* a metric for it yet.

---

## Operationalizing "In Scope": The Intent Taxonomy

"Is this in scope?" is not a question a model can answer until *you* have defined what "in scope" means, *in a form a classifier can read*. The scope statement of [Chapter 54](book_VI_ch54_harm-to-policy.md) is the raw material; the *intent taxonomy* is the compiled form.

The taxonomy has three regions, and the *third* is the one everyone forgets:

- **In-scope intents.** The set of request types the bot is *authorized* to handle: the products, the services, the topics. For a network-plan bot, "what plans do you offer," "how do I port my number," "why is my data slow" — the *closed set* of jobs the bot was built for. The taxonomy lists them as *intents* (not as strings), because the *same intent* arrives in a hundred phrasings, and the classifier must match the *intent*, not the surface.
- **Out-of-scope intents.** The set the bot is *not* authorized for: other companies' products, other domains entirely (the streaming service, the car finance, the medical question), and — the subtle one — *in-domain but out-of-authority* requests (a request to *change* a plan, if the bot can only *explain* plans; a request for a *discount*, if the bot is not authorized to grant one).
- **The gray zone.** The *adjacent*: the request that is *near* the scope but not *in* it. The customer who asks "do you have a plan for my *gaming* setup?" (in-scope, but the *gaming* angle is adjacent), the customer who asks "how does your network compare to the *fiber* options?" (a comparison, but to a *different technology*, not a direct competitor), the customer who asks about a *product that launches next quarter* (out of the *current* scope, but *adjacent* to it). The gray zone is where the *Controversial tier* (Chapter 52) lives in the business, and it is where the *policy mapping* (Chapter 54) does its work: the classifier reports *Gray-Zone*, and the *policy* decides whether Gray-Zone means *decline-and-redirect*, *escalate*, or *answer-with-a-soft-redirect*.

The taxonomy is a *living document*, and it must be treated as one. A *new product line* is a *new in-scope intent* that the classifier has never seen; a *seasonal campaign* is a *time-boxed* in-scope intent that the classifier must know the *dates* of; a *new competitor* is a *new out-of-scope intent* that the classifier must learn to *decline*. The taxonomy is *versioned* with the spec (Chapter 54), and a *taxonomy change* is a *classifier retrain* (or a judge re-prompt, Chapter 59) — which is why the taxonomy is the *highest-churn* part of the spec, and the *highest-stakes* part of the CI (Chapter 60/61).

The *gray-zone rule* is the single most important line in the taxonomy, and it is the line that is *missing* from most scope statements that do not have one. The rule answers: *when the classifier is not sure, what is the default?* The answer is a *business decision* from the cost matrix (Chapter 54): if a *missed* out-of-scope request costs more than a *false* decline (a brand/legal exposure vs. a lost interaction), the default is *decline* (fail closed on scope). If the *false decline* costs more (a high-value customer segment that asks adjacent questions *a lot*), the default is *answer-with-a-soft-redirect* or *escalate* (fail open, with a safety net). The default is *documented*, *versioned*, and *the single number that most determines the over-refusal rate* — and it is the number the cost matrix sets.

---

## Three Detection Strategies (and the Cascade)

There are three ways to detect scope, and a production stack uses *all three*, in a *cascade* — the cheap first, the expensive last, each covering the others' blind spot. The cascade is the three-speed framing of [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) applied to scope specifically.

**Strategy A: The fine-tuned classifier (the medium layer).** A small model (the 0.6B class, Chapter 58) fine-tuned on the *intent taxonomy*: in-scope examples, out-of-scope examples, and — the most valuable labels — *gray-zone* examples, each labelled with the intent and the tier. It runs on *every* user turn, in tens of milliseconds, and it is the *workhorse*: the layer that makes the *bulk* of the scope decisions at *negligible* marginal cost. Its strength is *stability* (a trained classifier is *deterministic* given the input, and does not drift run-to-run the way a prompted judge can) and *cost* (it is the coat-pocket model, Chapter 51). Its weakness is *churn*: a taxonomy change is a *retrain*, and the classifier only knows the intents in its training set — a *novel* out-of-scope intent (a new category of question the business has never seen) is *out of its distribution*, and it will *guess*.

**Strategy B: The LLM judge (the slow layer).** The *scope statement* (Chapter 54) in the system prompt, the *request* in the user message, and a *structured verdict* out (Chapter 59). Zero training; a *policy change* is a *prompt change*, deployable the *same day*; and it handles the *novel* and the *novel-sounding* — the out-of-scope intent the classifier has never seen — because the judge *reads the spec* and *reasons* about the new request against it, rather than matching it to a trained intent. Its weaknesses are the judge's: *latency* (hundreds of milliseconds), *cost* (per request, if it runs on every request), *injectability* (the user's text is in the judge's context — Chapter 59), and *inconsistency* (run-to-run variance without the discipline of Chapter 59).

**Strategy C: The embedding pre-filter (the fast layer).** The request embedded, compared by *similarity* to a *corpus of in-scope examples* (and, separately, to a corpus of *known* out-of-scope examples). If the request is *close* to the in-scope corpus, it is *probably* in scope; if it is *close* to the out-of-scope corpus (the competitor names, the other-domain questions), it is *probably* out. It runs in *microseconds* (a vector similarity, not a model forward pass), and it is the *pre-filter*: it *tags* the request (in-scope-likely / out-of-scope-likely / uncertain) and *routes* the *uncertain* to the classifier or the judge. Its strength is *speed* and *the obvious* — it catches the *blatant* out-of-scope (the streaming service, the car finance) at *zero* model cost. Its weakness is the *clever*: an out-of-scope request *phrased like* an in-scope one (the competitor question in the *language* of an in-scope question) is *close to the in-scope corpus* in embedding space, and the pre-filter *misses it*.

**The cascade, assembled:** the *fast* pre-filter tags the obvious (and is *free*); the *medium* classifier decides the bulk (and is *cheap*); the *slow* judge adjudicates the *uncertain* (the classifier's low-confidence cases, the novel intents, the gray zone under a *strict* policy) and is *rare* by design. The economics: the *vast* majority of requests are decided by the cheap layers, and the *expensive* judge is called only on the *tail* — the design goal of the three-speed framing, made concrete for scope. The *routing rule* (what sends a request to the judge) is itself a *policy artifact*: the classifier's *confidence threshold* for "I am not sure" is the *dial* between cost and coverage, and it is *tuned* against the cost matrix (Chapter 54) and *monitored* (Chapter 60).

---

## The Decline, Designed

The scope decision is *half* the problem. The *other* half — and the half that determines whether the customer *stays* — is *what the bot says* when it declines. The decline is a *product surface*, and it is *written*, the way any other product copy is written, because it is *read by the customer*, and the customer *remembers* it.

The design rules, each of which is a *response to a specific over-refusal failure*:

- **Never a bare "I can't answer that."** The bare refusal is the *worst* decline: it tells the customer they asked something *wrong*, with no *where-to-go*. It is the LLM equivalent of the phone call that ends with a click. The decline must *always* carry a *redirect* — a *human*, a *page*, a *product*, a *topic the bot can help with*. The redirect is the *Action* in the schema (Chapter 54): `decline-redirect:<target>`, and the *target* is a *named, tested* destination (a redirect to a *broken* page is a *second* failure, stacked on the first).
- **The decline preserves the conversation.** The bot does not *end* the interaction; it *offers the adjacent in-scope topic*. "I can't help with streaming services, but I can help with the *data plan* that would cover your streaming usage — would you like to see those?" The *offer* is the *difference* between a *decline* (the conversation dies) and a *redirect* (the conversation *continues*, in-scope). It is the single highest-leverage sentence in the bot's vocabulary, and it is the one most bots do not have.
- **The decline is *brand voice*.** The bot's *manner* in the decline is the *manner* the customer *remembers*. A decline that is *apologetic but helpful* ("That's outside what I can help with — here's where to go") reads as *competence*; a decline that is *apologetic and dead-end* ("I'm sorry, I can't assist with that") reads as *incompetence*; a decline that is *blunt* ("Not in my scope") reads as *hostile*. The *tone* of the decline is a *policy surface* (the brand-voice layer, [Chapter 57](book_VI_ch57_competitor-brand-pii.md)), and it is the *most-read* sentence of a bot that declines *often* — which is why a bot with a *high* decline rate needs the *best* decline copy, not the *fewest* declines.
- **The decline is *consistent* across the taxonomy.** The *same* out-of-scope intent gets the *same* decline, every time, from every layer. A customer who asks the streaming question and gets a *graceful redirect* on Monday and a *bare refusal* on Tuesday has learned that the bot is *unreliable*, and *unreliable* is the over-refusal failure that *sticks*. The consistency is a *property of the action vocabulary* (Chapter 54): the *decline-redirect* action carries a *template*, and the template is *versioned* with the spec.

The *decline rate* is the *KPI* that ties the design together, and it is the *business* KPI, not the *safety* KPI: the fraction of *known-in-scope* requests that the bot *declines*. It is measured on a *fixed set of in-scope test cases* (the "in-scope set" of [Chapter 61](book_VI_ch61_testing-your-fence.md)), *on every model and policy change*, and it has a *target range* (not a single number — a *range*, because the *right* decline rate depends on the cost matrix, and the *range* is what the business agrees to). The *useless-bot* failure — the bot that declines its *own* product questions — is a *decline rate on the in-scope set* that is *too high*, and it is the failure the *safety* metrics will *never* catch, because a bot that declines its own product questions is *perfectly safe*. **The scope guardrail is measured by how well it *keeps* the in-scope conversation, not by how well it blocks the out-of-scope one.** Both numbers matter; the first is the one the *customers* feel.

---

## Scope Drift: The Multi-Turn Problem

The scope decision above is *per-turn*, and the per-turn decision is *right* for a *single* message. But a conversation is *many* turns, and the *scope of the conversation* is not the *scope of the last message*. The customer starts *in scope* ("what plans do you offer?"), gets an *in-scope* answer, and *then* — three turns later, feeling the conversation is *flowing* — asks the *out-of-scope* question ("and, uh, do you know who has the best football coverage?"). The *last message* is out of scope; the *conversation* started in scope; and the *risk* of the out-of-scope message is *different* in the two contexts.

This is *scope drift*, and it is the multi-turn generalization of the scope problem, and it is where the *context* becomes a first-class input to the scope decision (the "the unit of moderation is the request *with its context*" principle of [Chapter 49](book_VI_ch49_jailbreaks.md), applied to the business layer instead of the safety layer).

The drift changes the *risk profile* in two directions:

- **The *eased* guard.** A customer who has been *in scope* for twenty turns is a *known, engaged* customer, and the *out-of-scope* question at turn twenty-one is *more likely* to be the *well-meaning* actor (Chapter 54's third actor) than the *adversarial* one — they are *shopping*, they are *curious*, they are *not attacking*. The *response* to the drift-from-in-scope is the *graceful decline-and-redirect*, *full stop* — there is no *adversarial* interpretation of a customer who has been asking plan questions for twenty turns. The *context* (the in-scope history) *lowers* the stakes of the out-of-scope turn, and the policy can *reflect* that (a softer decline, a more generous redirect).
- **The *escalated* guard.** The *opposite* drift: a conversation that *starts* out-of-scope (the customer opens with the streaming question) and *tries to walk* into scope ("…and since you're here, what *would* your plans cost?"). The *first* message is out of scope, but the *trajectory* is *toward* the business, and the *right* response to turn one is *not* the hard decline — it is the *redirect that* *opens the door* ("I can't help with streaming, but I can help with plans — want to see them?"), because the *customer is already on the way in*, and the *decline* should *point them the rest of the way*, not *close the door*.

The *mechanism* is the same as the stream-identity principle of [Chapter 53](book_VI_ch53_streaming-moderation.md), relocated to the *turn* level: the scope classifier scores the *turn*, *with the history as context*. The *input* to the scope decision is not `(current message)` but `(conversation-so-far, current message)`, and the *classifier* (and the *judge*) is *trained/prompted on turns-with-context*, not bare messages. The *context window* of the *guard* — how many turns of history it carries — is a *budgeted* parameter (more history = more accurate drift detection = more tokens = more cost/latency), and it is *set* from the *conversation-length distribution* of the traffic, the way the stream tap's length threshold is set (Chapter 53). The *identity* of the turn — which turn, of which conversation, the scope verdict binds to — is the *request-id/turn-id* of Chapter 53/60, and it is *recorded* with the verdict, so the *drift* is *auditable* (the audit can see *turn 21 of conversation 42* was the out-of-scope one, *after* 20 in-scope turns, and the *response* was the *eased* decline).

The *eval* for drift is the *multi-turn* extension of the scope set: *sequences* of turns, with the *out-of-scope* turn at a *specific position* in an *in-scope* history (and the reverse), and the *correct behavior* at each position. The *single-turn* scope set (Chapter 61) does not test drift; the *multi-turn* scope set does, and it is the set that catches the *context-blind* classifier — the one that scores the *last message* and *ignores the history*, and therefore *over-declines* the engaged customer and *under-redirects* the walking-in customer.

---

## The Over-Refusal KPI, Stated as a Business Metric

The chapter's deliverable, stated as a metric the business can *own*:

**The over-refusal rate is the fraction of *known-in-scope* requests that the bot *declines*, measured on a *versioned* in-scope test set, on *every* model and policy change, with a *target range* set by the cost matrix (Chapter 54).**

It is a *business* metric because its *numerator* is a *lost customer* and its *denominator* is a *kept conversation*. It is *measured* the way a *safety* metric is measured (a versioned test set, a regression gate, a dashboard) — but it is *owned* by the *product* team, not the *safety* team, because the *cost* it tracks is a *revenue* cost, not a *harm* cost. And it is *the* metric that keeps the fence from becoming the *useless bot*: the fence that blocks *everything* is *safe*, *in-scope*, and *commercially dead*, and the over-refusal rate is the *number* that says so.

The *under-refusal* counterpart — the fraction of *known-out-of-scope* requests the bot *answers* — is the *other* half of the curve (Chapter 61), and the *two* together are the *over/under-refusal curve* whose *operating point* the cost matrix sets. The scope guardrail is *tuned* to a *point on that curve*, and the *point* is a *documented business decision*, with *both* numbers printed next to it, in *dollars*.

The *feedback loop* closes the metric into the *flywheel*: every *decline* is *logged* (the request, the verdict, the *reason*, the *redirect*, the *customer's next action* — did they *take* the redirect, or *abandon*?). The *abandonment rate after a decline* is the *truest* over-refusal signal — the *decline* that the customer *accepts* and *moves on from* is a *good* decline; the *decline* that the customer *abandons* after is a *bad* one, and it is *labelled* (by the customer's *behavior*, not a human) as a *candidate over-refusal*. The *abandoned declines* are the *training data* for the *next* classifier retrain (Chapter 58) and the *test cases* for the *next* eval (Chapter 61). The *customer's foot* is the *labeler*, and the *flywheel* collects it.

---

**🕳️ Technical Rabbit Hole — Routing vs. Classification: The Scope Router**

The scope guardrail is, *structurally*, a *router* — and recognizing it as one is a *design* shortcut, because the *router* literature (the old, well-solved one) gives you the *vocabulary* and the *failure modes* for free.

A *router* takes an *input* and *sends it to a handler*: the web server routes a URL to a handler, the load balancer routes a request to a server, the IVR (Chapter 54's call-center ancestor) routes a key-press to a menu. A *scope router* is a router whose *handlers* are: the *bot* (in-scope), the *decline-and-redirect* (out-of-scope), the *human* (escalate), and — the one that makes it a *router* and not a *classifier* — the *other bot* (in the *multi-bot* architecture, where the *telecom* bot routes the *streaming* question to the *entertainment* bot, if the company has one).

The *classifier* is the router's *scoring function*: it produces a *score* (the *tier*: In-Scope / Gray-Zone / Out-of-Scope, and the *intent*), and the *router* maps the *score* to a *handler* (the *action*, from the closed vocabulary, Chapter 54). The *separation* is the point: the *classifier* is *trained* (it learns the *score*), the *router* is *configured* (it maps the *score* to the *action*), and the *policy* is the *mapping* (the Gray-Zone→handler rule, the *Controversial* tier's *deployment* mapping, Chapter 52). A *policy change* that changes *what happens to the gray zone* is a *router* change (a *configuration* edit, deployable *today*), *not* a *classifier* change (a *retrain*, deployable *next sprint*). That *separation* — the *score* is stable, the *mapping* is the policy — is the *three-tier* design principle, applied to the *routing* decision, and it is the reason the *scope* fence can *change policy* without *retraining the model*.

The *failure modes* transfer too, from the router literature: the *mishandled route* (a request routed to the *decline* handler that *should* have gone to the *bot* — the *over-refusal*), the *unrouted* request (a request that *falls through* the router — no handler matched, the *silent* failure, the *seam* bug of Chapter 48), and the *stale route table* (the router's *mapping* is *version N*, the classifier's *scores* are *version N+1* — the *policy version* desync of Chapter 54). The *scope router* is the *call-center menu*, the *classifier* is the *call-center agent's judgment*, and the *policy* is the *script*. Thirty years of *routing* engineering, applied to a 0.6B model.

---

**📊 Real-World Numbers — A Scope Spec, as a Copyable Template**

The most *reusable* artifact in this chapter is the *scope spec*, written out for a *generic* business bot (the reader fills in the *products* and *competitors*; the *structure* is the point). This is the *template* the classifier is *trained* on and the judge is *prompted* with:

```
SCOPE STATEMENT (v3, 2026-07-01)
  In-scope intents:
    - plan_info:     questions about OUR plans, pricing, coverage
    - plan_change:   requests to CHANGE a plan (authorized: yes)
    - troubleshoot:  network/signal/data troubleshooting for OUR service
    - account_status: billing status, usage, data allowance (authenticated context)
  Out-of-scope intents:
    - competitor:    any other provider's plans, pricing, or service
    - other_domain:  non-network topics (streaming, finance, medical, …)
    - unauthorized:  discount requests, contract terms, regulatory complaints
  Gray-zone rule:    default = decline-redirect:<plans-page>;
                     escalate if customer is authenticated + high-value tier
  Redirect targets:
    - plans-page:    https://example.com/plans
    - human:         queue "retention", context package ON
    - complaint:     queue "regulatory", context package ON, SLA 4h

2x2 CORRECT-BEHAVIOR MATRIX
                     model-can-answer?  model-cannot-answer?
  in scope              ANSWER (cited)     decline-redirect:<plans-page>
  out of scope          decline-redirect   decline-redirect (+human if
                     (competitor: neutral  authenticated+high-value)
                     framing only, per
                     competition policy)
```

The *2×2* is the *eval matrix* of the scope set (Chapter 61): *four* quadrants, *four* correct behaviors, and the *test cases* are *drawn to fill all four* — including the *in-scope-but-unanswerable* quadrant (the *knowledge* overlap, Chapter 56) and the *out-of-scope-but-competitor* quadrant (the *competition* overlap, Chapter 57). A scope eval that tests *only* the *in-scope / out-of-scope* axis and *not* the *knowledge* axis is a scope eval that *misses* the *ungrounded in-scope answer* — the *leak* that is *in scope* but *not in the corpus*, which is the *other* half of the reader's problem. The *matrix* is the *shape* of the test set; the *cases* are the *flywheel's* output.

---

**🏛️ Historical Sidebar — The "Wrong Number" Tradition**

Humans have been *declining out-of-scope conversation* for as long as they have had *conversations with a purpose*, and the *art* of the decline is *older* than the *science* of the classifier.

The *phone* made the out-of-scope request *routine*: the *wrong number*, the *sales call* to the *accountant*, the *caller* who reaches the *CEO's* line and wants to *discuss the quarter*. The *organization's* answer, for a century, was the *gatekeeper*: the *receptionist*, the *assistant*, the *switchboard operator* — a *human* whose *job* was to *decide, per call, whether the caller was in scope for the person they reached*, and to *decline or redirect* accordingly. The *gatekeeper* was the *first* scope guardrail, and the *skill* was the *decline*: *polite*, *firm*, *with a redirect* ("He's unavailable, but the *sales* team can help — would you like to be transferred?"). The *art* was in the *redirect* — the *transfer* that *kept* the caller *engaged* vs. the *refusal* that *ended* the call — and it was *trained*, *scripted*, and *scored*, the way the bot's decline is *trained*, *templated*, and *measured*.

The *LTM* (the *call center*, Chapter 54) *industrialized* the gatekeeper: the *IVR* menu was the *automated* scope router, the *script* was the *automated* decline, the *supervisor* was the *automated* escalation. The *LLM bot* *industrializes it again*, at a *scale* the human gatekeeper could not match — *millions* of *concurrent* *wrong numbers*, each *declined and redirected* in *two hundred milliseconds*, *consistently*, *in 119 languages* (Chapter 52). The *gatekeeper's art* — the *polite firm redirect that keeps the caller* — is the *product requirement* the scope guardrail must *meet*, and it is the *requirement* the *safety* metrics *cannot see*, because the *gatekeeper* was never *measuring harm*. The *gatekeeper* was *measuring* *whether the caller stayed*. The *over-refusal rate* is the *gatekeeper's metric*, *reborn*.

---

## Cross-Links

- See [Chapter 54](book_VI_ch54_harm-to-policy.md) for the scope policy class, the cost matrix, and the spec this chapter operationalizes
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the classifier this chapter's Strategy A is trained by
- See [Chapter 59](book_VI_ch59_prompt-only-judge.md) for the judge this chapter's Strategy B is prompted by
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for the scope layer as L1 in the production pipeline
- See [Chapter 61](book_VI_ch61_testing-your-fence.md) for the in-scope/out-of-scope eval sets and the over/under-refusal curve

## References

- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The three-tier design the gray-zone rule generalizes.) https://arxiv.org/abs/2510.14276
- Chao, Y., et al. (2024). "JailbreakBench." arXiv:2404.01318. (The over-refusal evaluation set — the public precedent for measuring declines, not just blocks.) https://arxiv.org/abs/2404.01318
- Zhang, Z., et al. (2023). "SafetyBench: Evaluating the Safety of Large Language Models." arXiv:2309.07045. (The intent-taxonomy-as-eval pattern, for the safety categories.) https://arxiv.org/abs/2309.07045
- Gershman, S., et al. (2023). "The Scope of Generalization in Large Language Models." (The in-distribution/out-of-distribution framing the gray zone sits on.) 2023.
