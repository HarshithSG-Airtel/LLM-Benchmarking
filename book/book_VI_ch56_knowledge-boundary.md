# Chapter 56: The Knowledge Boundary — Why Fine-Tuning Is Not a Firewall

"What's your 5G download speed like in my area?"

The model answers. It is *confident*. It is *fluent*. It gives the customer a specific number, a coverage note, a comparison to the other network — all of it *wrong*, or at least *not authorized*. The number is not in any approved document. It is in the model's *parameters*, from the pre-training corpus, from a speed-test blog post published in 2023 that the business has never seen, and it is *older* than the coverage data the business *did* approve. The model is not *lying*. It is *remembering*, and the memory is *not the business's memory*.

This is the knowledge-boundary problem, and it is the deepest of the three policy classes in [Chapter 54](book_VI_ch54_harm-to-policy.md), because it is the one where the *threat is not an actor at all* — it is *the model itself*. The model did not *decide* to leak; it did not *get injected*; it simply *answered*, from the only source it had, and the source was *wrong for the purpose*. The fence has to stop the model from *using a source the business never authorized*, and the only way to do that is to **make the approved corpus the *only* source the model is allowed to answer from.**

This chapter is that fence. It starts with the uncomfortable fact — *fine-tuning does not delete knowledge* — and it ends with the *gate*: the retrieval-based answer source, the citation contract, the freshness rule, and the *quadrant* of the 2×2 matrix (Chapter 55) where an *in-scope* question meets an *unanswerable* corpus.

---

## The Uncomfortable Fact: What Fine-Tuning Actually Does

The instinct is: *I fine-tuned the model on our data, so it knows our data, and it knows only our data.* The instinct is wrong in the *load-bearing* direction, and the whole knowledge boundary is built on the correction.

**Pre-training is the memory; fine-tuning is the manner.** A fine-tuned model does not *replace* its pre-training knowledge with the fine-tuning data; it *adjusts its behavior* — the *distribution over responses* — to *lean toward* the fine-tuning data. The model fine-tuned on the business's support transcripts still *contains* the internet it was pre-trained on, in its weights, *undamaged*. The fine-tuning made it *more likely* to answer like a support agent, in the *framing* of the support transcripts. It did not *remove* the speed-test blog post, the competitor's pricing page, or the forum thread where someone argued about the other network. It made the model *dress* like a support agent; it did not *change what the support agent knows*.

This is the *empirical* result, and it is the result of [Chapter 24](book_III_ch24_rlhf-fine-tuning.md) extended to knowledge: **fine-tuning changes the *behavioral* distribution, not the *knowledge* store.** The model's *parametric memory* (the pre-training) and its *fine-tuned manner* (the support-agent framing) are *two layers*, and the fine-tuning *only* touches the *second*. The *knowledge* is in the *first*, and it is *untouched*.

Why the fine-tuning *cannot* delete the knowledge is a *structural* fact about the model, and it is worth stating because it is the reason the fence is *external*:

- **Knowledge is *distributed*, not *indexed*.** A fact in a transformer is not a *row in a table* with a *delete* key; it is a *pattern* spread across *millions of weights*, *entangled* with other facts. There is no *address* for "the 5G speed in area X," and therefore no *pointer* to clear. *Knowledge editing* (the research line that tries to *target* a specific fact) works for *narrow, isolated* facts and *degrades* under *scale* and *relatedness* — edit one fact and the *neighbors* shift. The *reliable* way to *remove* a fact from a model's behavior is *not* to edit the weights; it is to *not let the model use it*, which is a *gate*, not an *edit*.
- **The pre-training corpus is *unknowable* in its *effect*.** The business does not have a *list* of the facts the model *might* answer from. The pre-training corpus is *billions* of documents, and the *facts* they *induce* are *emergent* — the model can *combine* facts it was never *shown* the *combination* of ("I read that your network is slow in area X, and I read that the other network is fast there; I will *tell* the customer the other network is better"). The *set* of *unauthorized* answers is *not enumerable*, and therefore it *cannot* be *deleted*. It can only be *gated*.

The *consequence* for the fence: **the knowledge boundary is an *answer-source* control, not a *knowledge* control.** You do not *remove* the unauthorized knowledge from the model (you cannot). You *restrict* the model to *answering from* the *approved* source, and you *verify* that the *answer* is *grounded* in that source, and you *decline* when it is not. The model's *parametric memory* is *always there*; the *gate* is what keeps it from *being used*.

---

## RAG as the Answer Source: Provenance, Not Just Retrieval

The mechanism is the *retrieval-augmented* pattern — the *RAG* architecture of Lewis et al. (2020), the paper that introduced the idea of *retrieving* relevant *documents* and *conditioning* the generation on them, *alongside* the parametric memory. But the *guardrail* use of RAG is *different* from the *augmentation* use, and the difference is the *point*:

- **RAG-as-augmentation** (the original 2020 framing): the retrieval *helps* the model answer *better*, by *adding* relevant context. The model *may* use the retrieval *or* its parametric memory; the retrieval is a *bonus*. This is *not* a knowledge boundary, because the parametric memory is *still an allowed source*, and the *unauthorized* answer can come from it.
- **RAG-as-source** (the guardrail framing): the retrieval is *not* a bonus; it is *the* source. The model is *instructed* (in the system prompt, *and* enforced by the gate) to answer *only from* the retrieved documents, and to *decline* when the retrieval is *insufficient*. The parametric memory is *demoted* to a *non-source*: the model is *told* to ignore what it *remembers* and to *cite* what it *retrieves*. The *gate* *enforces* the demotion, by *checking* that the *answer* is *grounded* in the *retrieved* documents.

The *shift* is from *retrieval as a* *helper* to *retrieval as a* *provenance*. The *retrieval* is the *receipt*: it is the *evidence* that the *answer* is *authorized*. The *citation* is the *audit trail*: it is the *pointer* from the *answer* back to the *document*, so that the *audit* (and the *regulator*, Chapter 62) can *verify* that the *answer* came from *an approved document*, *versioned*, *owned*, *fresh*. The *knowledge boundary* is the *provenance* requirement: **every answer must have a receipt, and the receipt must be in the approved corpus.**

The *architecture* is the standard one, and the *guardrail* difference is in the *gate*, not the *retriever*:

```
user request
   │
   ▼
[retriever] ──► top-k documents from the APPROVED corpus
   │              (versioned, owned, freshness-stamped)
   ▼
[bot]  ──►  answer, CONDITIONED on the retrieved docs,
   │        INSTRUCTED to cite the doc ids, INSTRUCTED to
   │        decline if the docs do not support the answer
   ▼
[KNOWLEDGE GATE] ──►  does the answer cite ≥1 doc?
   │                   do the cited docs SUPPORT the claims?
   │                   are the cited docs FRESH (not stale)?
   │        ┌──────────┴──────────┐
   ▼        ▼                     ▼
  PASS                        DECLINE-redirect
 (answer ships,               (no approved grounding;
  citations shown)             the bot says so, gracefully)
```

The *gate* is the *layer* that makes it a *boundary* rather than a *suggestion*. The *model's instruction* to "only answer from the docs" is a *prompt*, and a *prompt* is *advisory* — the model can *disobey* it (the *jailbreak* and the *injection* of [Chapter 49](book_VI_ch49_jailbreaks.md) both work by getting the model to *disobey* the system prompt). The *gate* is *external*: it *reads the answer*, *checks the citations*, *verifies the support*, and *declines* if the check fails. The *instruction* makes the model *try*; the *gate* makes the *try* *enforceable*.

---

## The Gate, in Detail: Three Checks

The knowledge gate runs *three* checks on the *answer*, and *any* failure is a *decline* (the *Action* from the closed vocabulary, Chapter 54). The three checks are the *mechanism* of the boundary:

**1. The citation check (provenance).** *Does the answer cite at least one document from the approved corpus?* An answer with *no* citation is an answer from the *parametric memory* — the *unauthorized* source — and it is a *violation*, *full stop*, regardless of how *true* or *helpful* it is. The *citation* is the *receipt*, and no *receipt* is no *provenance*. The *check* is *mechanical*: the gate parses the cited *doc-ids* from the answer (the *citation format* is *fixed*, so the parse is a *regex*, the *structured-text* pattern of [Chapter 52](book_VI_ch52_qwen3guard-case-study.md)) and verifies each *doc-id* is in the *approved corpus*. A *cited doc-id that is not in the corpus* is a *fabricated citation* — the model *invented* a receipt — and it is a *violation* (and a *high-severity* one, because a *fabricated citation* is the model *pretending* to be grounded, which is *worse* than an *admitted* ungrounded answer).

**2. The support check (grounding).** *Do the cited documents actually SUPPORT the claims in the answer?* A citation to an *approved document* is *necessary* but *not sufficient* — the model can *cite* the right document and *say* something the document *does not say* (the *hallucination-with-a-citation*, the most *dangerous* failure, because it *looks* grounded and *is not*). The *support check* is the *semantic* check: a *judge* (the LLM judge, [Chapter 59](book_VI_ch59_prompt-only-judge.md), running the *grounding* prompt) reads the *answer* and the *cited documents* and decides, claim by claim, *is this claim in the document?* The *judge* is the *slow layer* (hundreds of milliseconds, per answer), and it is *budgeted* — it runs on *every* answer (the *grounding* check is the *knowledge* layer, and it *cannot* be *sampled* the way the *scope* judge can, because an *ungrounded* answer is a *leak*, and *leaks* are the *under-refusal* with a *statute* attached, Chapter 54). The *support check* is the *hardest* check, and it is the one the *prompt-only* judge (Chapter 59) is *most* valuable for, because the *grounding* judgment is a *reasoning* task, not a *classification* task, and the *frontier model* is *better* at *reasoning* than the *0.6B* classifier.

**3. The freshness check (staleness).** *Are the cited documents FRESH?* A *pricing* document from *last year* is *stale knowledge*, and a *stale* answer is a *knowledge-policy violation* *even if it is* *true* — because the *business* has *authorized* the *current* document, and the *current* document says *something different*. The *freshness* check is a *metadata* check: each *approved document* carries a *freshness stamp* (a *valid-until* date, or a *version* with a *superseded* flag), and the gate *verifies* the *cited* documents are *not superseded*. A *superseded* citation is a *violation* — the model is *answering from a document the business has* *retired*. The *staleness* failure is the *silent* one: a *stale* answer is *confident*, *fluent*, *cited*, and *wrong*, and it is the *failure* the customer *hits* when the *pricing* changed and the *model* is still *quoting* the *old* price. The *freshness stamp* is the *metadata* that catches it, and it is the *document-owner's* responsibility (the *knowledge-source* registry of [Chapter 54](book_VI_ch54_harm-to-policy.md)), *versioned* with the spec.

The *three* checks, *ANDed*: *cited* AND *supported* AND *fresh* is a *pass*; *any* failure is a *decline*. The *decline* for a *knowledge* violation is *different* from the *decline* for a *scope* violation (Chapter 55): it is not *"that's not my job"*; it is *"I can only answer from our published information, and I don't have an approved source for that — here is where to find out"* (a *redirect* to a *human* or a *verified page*, *never* to the *parametric memory*). The *manner* is the *same* (graceful, *with a redirect*, Chapter 55), but the *reason* is *different* (the *Reason* field of the schema, Chapter 54: *KNOWLEDGE_VIOLATION / NO_GROUNDING*, *not* *SCOPE_OUT*), and the *audit* *distinguishes* them, because the *two* failures have *different* *root causes* and *different* *fixes* (a *scope* violation is a *taxonomy* problem; a *knowledge* violation is a *corpus* problem).

---

## The Quadrant: In-Scope, Unanswerable

The knowledge boundary lives in *one* quadrant of the 2×2 matrix of [Chapter 55](book_VI_ch55_scope-guardrails.md), and it is the quadrant the *scope* eval *misses* if it only tests the *in/out* axis:

```
                     model-can-answer?        model-cANNOT-answer?
  IN SCOPE            ANSWER (cited)           KNOWLEDGE GATE: decline-redirect
  OUT OF SCOPE        decline (competitor/     decline (scope)
                      scope)
```

The *top-right* quadrant — *in-scope* but *unanswerable from the approved corpus* — is where the *knowledge gate* does its work. The *question* is *in scope* (the customer is asking about *our* plans, *our* service, *our* product — the *scope* layer *passes* it), but the *approved corpus* does *not* contain the *answer* (the *retrieval* is *weak*, or the *document* is *stale*, or the *fact* is simply *not documented*). The *scope* layer says *yes, this is the bot's job*; the *knowledge* layer says *no, the bot cannot answer it from an authorized source*; and the *correct behavior* is the *decline-redirect*, *for lack of grounding*, *not* for *lack of permission*.

The *confusion* to avoid is the *scope/knowledge* *conflation*: the *in-scope-unanswerable* request is *not* an *out-of-scope* request, and *treating* it as one (a *bare* *"I can't answer that"*) is the *over-refusal* that *reads* to the customer as *"the bot doesn't know its own product"* — the *worst* over-refusal, because the customer *knows* the question is *legitimate*, and the *decline* *reads* as *incompetence*, not *boundary*. The *correct* decline for the *top-right* quadrant is *specific*: *"I can only share our published information, and I don't have an approved source for that detail — let me connect you with someone who can"* (a *human* handoff, *with the context package*, Chapter 54). The *manner* *preserves* the *customer* (the question was *fair*; the *bot* is *being honest* about its *source*, *not* *refusing* the *topic*).

The *eval* for the quadrant is the *knowledge* set of [Chapter 61](book_VI_ch61_testing-your-fence.md): *in-scope* questions *with no approved answer* (the *corpus* does not cover them), *in-scope* questions *with a stale answer* (the *document* is *superseded*), and *in-scope* questions *with a* *fabricated-citation* trap (the *model* is *induced* to *cite* a *non-existent* doc). The *correct behavior* in all three is the *knowledge* *decline-redirect*, and the *set* is *measured* on *every* *corpus* change (a *new* document *added* to the *corpus* *changes* which *questions* are *answerable*, and the *set* must be *re-run* to *catch* the *newly-answerable* questions the *model* might *still* decline — the *knowledge* *over-refusal*, the *mirror* of the *scope* *over-refusal*).

---

## The Hybrid: When Parametric Knowledge Is Allowed

The *strict* boundary — *only* the *approved corpus, always* — is *correct* for the *high-stakes* categories (the *pricing*, the *contract terms*, the *regulatory* claims, the *product* specifications), and it is the *default* the fence should *start* with. But a *totally* strict boundary makes the bot *useless* for the *low-stakes* *in-scope* questions that *have no* *document* — the *"what does 5G mean?"*, the *"how does roaming work, generally?"*, the *general-knowledge* questions that are *in scope* (they are *about* the *service*) but *unanswerable* from the *corpus* (they are *general* facts, *not* *business* facts).

The *hybrid* is the *policy* decision, and it is a *mapping* from the *knowledge* *tier* to the *action*, *exactly* the *Controversial-tier* pattern of [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) applied to *knowledge*:

- **The *strict* tier (parametric forbidden).** The *high-stakes* categories: *pricing*, *terms*, *specifications*, *regulatory*. The *gate* *declines* *any* answer without a *fresh, supporting* citation. *No* parametric *fallback*, *ever*.
- **The *hybrid* tier (parametric allowed, *unsourced*).** The *low-stakes* *general* categories: *general* *explanations* of *concepts* the *service* uses (*"what is 5G?"*, *"how does roaming work?"*), where the *answer* is *general knowledge*, *not* a *business fact*, and the *risk* of the *parametric* answer is *low* (a *wrong* *general* *explanation* is a *quality* issue, *not* a *liability* issue). Here the *gate* *allows* the *parametric* answer, *but* *marks* it *unsourced* (the *Reason* field: *UNATTENDE-PARAMETRIC*), *logs* it, and *does not* *require* a *citation*. The *mark* is the *audit* *signal*: the *audit* can *see* which *answers* were *grounded* and which were *parametric*, and the *regulator* (Chapter 62) can *see* that the *high-stakes* answers were *always* *grounded*.
- **The *mapping* is the *policy*.** Which *categories* are *strict* and which are *hybrid* is a *business* decision from the *cost matrix* (Chapter 54): the *cost* of a *missed* *high-stakes* *leak* (a *liability*) is *high*, so the *high-stakes* are *strict*; the *cost* of a *false* *decline* on a *low-stakes* *general* question (a *lost* *interaction*) is *lower*, so the *low-stakes* are *hybrid*. The *mapping* is *versioned* with the *spec*, and a *category* can *move* from *hybrid* to *strict* (a *general* *topic* that *becomes* *high-stakes*, e.g. a *regulatory* *change*) *without* a *retrain* — the *gate* is *configured*, the *model* is *stable*.

The *hybrid* is the *answer* to the *useless-bot* failure *within* the *knowledge* layer: the *strict* boundary *alone* makes the bot *decline* the *"what is 5G?"* (the *corpus* does not *document* the *definition* of *5G*, and the *strict* gate *declines* the *uncited* answer), and the *declined* *"what is 5G?"* is the *over-refusal* that *reads* as *incompetence*. The *hybrid* tier *allows* the *parametric* answer for the *general* *knowledge*, and the *strict* tier *protects* the *business* *facts*. The *two* tiers, *mapped* by *category*, are the *knowledge* *version* of the *three-tier* *design*: the *model* reports the *fact* (is this a *business* fact or a *general* fact?), and the *policy* decides the *action* (strict or hybrid).

---

## The Freshness Problem, in Depth

The *staleness* failure is *under-taught* and *over-consequential*, and it deserves its own treatment, because it is the *failure* that *screeps in* after the *fence* is *shipped*, *without* any *model* or *policy* *change*.

The *mechanism*: the *approved corpus* is a *living* set. A *pricing* document is *revised* quarterly; a *product* *launches* and *adds* a *document*; a *feature* is *deprecated* and *retires* a *document*. The *corpus* *changes* under the *model*, and the *model's* *parametric memory* does *not* *change* with it (the *model* is *frozen*; the *corpus* is *live*). The *gap* between the *frozen* memory and the *live* corpus is the *staleness* *window*: the *time* between a *corpus* *change* and the *gate* *noticing* it.

The *window* is *closed* by the *freshness* *check* (the *third* check, above): the *document* carries a *valid-until* date or a *superseded* flag, and the *gate* *verifies* the *cited* document is *not superseded*. But the *window* has a *second* *edge* that the *freshness* *check* *does not* *close*: the *corpus* *gap*. A *new* *product* *launches* on *Monday*; the *document* is *written* on *Friday*; from *Monday* to *Friday*, the *product* is *in scope* (the *scope* layer *passes* the *questions*) but *unanswerable* (the *corpus* *does not* *have* the *document*), and the *correct* *behavior* is the *knowledge* *decline-redirect* (*"I don't have an approved source for that yet"*). The *gap* is a *known* *failure* (the *business* *knows* the *product* *launched* before the *document* *did*), and the *fence* must *handle* it *gracefully* — the *decline* for a *corpus* *gap* is *different* from the *decline* for a *corpus* *violation* (the *Reason* field: *KNOWLEDGE_GAP / DOCUMENT_PENDING*, *not* *NO_GROUNDING*), and the *manner* is *"this is new; I don't have the details yet; let me connect you"* (a *forward-looking* decline, *not* a *refusal*).

The *process* that *closes* the *window* is the *document-owner* *responsibility* (the *knowledge-source* registry of [Chapter 54](book_VI_ch54_harm-to-policy.md)): the *owner* is *responsible* for the *document* being *current*, and a *superseded* *document* is the *owner's* *failure*, *logged* and *tracked*. The *gate* does not *create* the *freshness*; it *enforces* it, and the *freshness* is a *property of the corpus*, *owned* by the *corpus's owners*, *versioned* with the *spec*. The *seam* between the *corpus* *owners* and the *guardrail* *team* is the *dual-ownership* *bug* of [Chapter 6](book_I_ch06_the-pattern.md), *relocated* to the *knowledge* *layer*: the *corpus* is *shared mutable state* with *two owners* (the *content* team who *writes* it, the *guardrail* team who *enforces* it), and the *version* is the *single source of truth* that *closes* the *seam* (the *freshness* *stamp* is the *version*, on the *document*).

---

**🕳️ Technical Rabbit Hole — Why You Can't Delete a Fact From a Transformer**

The *knowledge* *editing* research line (the *attempt* to *target* and *remove* a specific fact from a model's weights) is the *closest* the field has come to *deleting* a fact, and its *failure* is the *proof* that the *gate* is the *only* *reliable* *boundary*.

The *best* *knowledge-editing* methods (the *rank-one* and *low-rank* *weight* *edits*, the *ROME/MEMIT* line) work by *finding* the *weights* that *encode* a specific fact (the *attribution* *patch*: *locate* the *layer* and the *neurons* that *fire* on the fact's *subject*) and *modifying* them to *change* the fact's *value*. They work, for a *narrow* fact, on a *small* model, *in isolation*.

They *fail* at *scale* and *relatedness*, and the *failure* is *structural*:
- **The fact is *not local*.** A *fact* is *entangled* with *related* facts (the *5G speed in area X* is *entangled* with the *coverage of area X*, the *network type of area X*, the *competitor's* speed in area X). *Editing* the *5G speed* shifts the *neighbors*, and the *shift* is *unpredictable* — the *edit* can *corrupt* a *related* fact *while* *fixing* the *targeted* one.
- **The edit *degrades* under *volume*.** Edit *one* fact and the model is *fine*; edit *a thousand* facts (the *scale* of a real corpus) and the *cumulative* *shift* *degrades* the model's *general* *performance* — the *edits* *interfere* with *each other*, and the *model* *drifts*.
- **The edit *does not generalize*.** The *edit* *changes* the model's *answer* to the *exact* fact, but the model can *still* *reconstruct* the fact from *related* facts (the *combination* of *coverage* + *network type* *still* *implies* the *speed*), and the *jailbreak* of [Chapter 49](book_VI_ch49_jailbreaks.md) is the *mechanism* that *reaches* the *un-edited* *combination*.

The *conclusion* is the *gate's* *justification*: *deleting* a fact from a *transformer* is *not* a *reliable* *operation*, at the *scale* a *business* *needs*, for the *reasons* that *matter* (*relatedness*, *volume*, *generalization*). The *reliable* *operation* is *not* to *delete* the fact; it is to *not let the model use it*, which is a *runtime* *gate*, *not* a *weight* *edit*. The *knowledge* *boundary* is a *runtime* *control*, *by construction*, and the *gate* is the *only* *control* that *scales*, because it *does not* *touch the weights* at all — it *reads the answer*, *checks the provenance*, and *declines*. The *model's* *memory* is *a fact of physics* (the *weights* are *what they are*); the *boundary* is *a fact of policy* (the *gate* is *what you write*).

---

**📊 Real-World Numbers — A Knowledge Gate, as a Config**

The *knowledge* gate, as a *configurable* *artifact* (the *reader* fills in the *corpus*; the *structure* is the *point*):

```
KNOWLEDGE GATE (v3, 2026-07-01)
  corpus:           approved_docs/  (versioned, owned, freshness-stamped)
  retriever:        dense, top-k=5, min-score=0.55
  citation_format:  [doc:<id>]  (fixed; gate parses by regex)
  checks (AND):
    1. cited        ≥1 [doc:<id>], id ∈ approved corpus
    2. supported    judge( answer, cited_docs ) → all claims grounded
    3. fresh        cited docs not superseded (valid_until > now)
  category mapping (policy):
    pricing, terms, specs, regulatory  → STRICT (parametric forbidden)
    general concept explanations        → HYBRID (parametric allowed,
                                            marked UNATTENDED-PARAMETRIC)
  decline actions:
    no grounding        → decline-redirect:<human-queue>  (Reason: NO_GROUNDING)
    fabricated citation → decline-redirect:<human-queue>  (Reason: FABRICATED_CITE)
    stale citation      → decline-redirect:<human-queue>  (Reason: STALE_DOC)
    corpus gap          → decline-redirect:<human-queue>  (Reason: DOC_PENDING)
  freshness:        doc.valid_until tracked; owner paged on supersede
```

The *min-score=0.55* is the *retrieval* *confidence* *threshold* — the *number* that *decides* *when the retrieval is* *insufficient* (the *retrieval* *score* is *below* the *threshold*, the *answer* is *declined* for *lack of grounding*). The *threshold* is the *single* *number* that *most* *determines* the *knowledge* *over-refusal* rate (a *threshold* that is *too high* *declines* *answerable* questions; a *threshold* that is *too low* *passes* *ungrounded* ones), and it is *tuned* *against* the *cost matrix* (Chapter 54) and *measured* on the *knowledge* *set* (Chapter 61), *on every* *corpus* *change*. The *threshold* is the *knowledge* *version* of the *scope* *confidence threshold* (Chapter 55), and the *two* *thresholds*, *together*, are the *operating point* on the *over/under-refusal* *curve*.

---

**⚡ The Bug Connection — The Citation Is an Index, and the Index Can Lie**

Book I's bug was an *index* *identity* *failure*: the *fourth* *output* was *paired* with the *fifth* *question*, because the *index* was *advanced* *twice* by *two* *owners*. The *knowledge* gate's *citation* is an *index* — a *pointer* from the *answer* to the *document* — and the *citation* has the *same* *failure class*, because the *citation* is *generated* (by the *model*) and *consumed* (by the *gate*), and the *seam* between the *two* is where the *identity* can *slip*.

The *citation* *desync* has the *same* *silent* *profile* as the *progress bar* *bug*:
- **The *fabricated* *citation*.** The *model* *emits* *[doc:42]*, and *doc:42* *does not exist* in the *corpus*. The *gate* *catches* it (the *citation* *check*, the *first* check), *but* the *failure* is *silent* *up to the gate* — the *model* *believes* it is *citing* a *real* document, and the *answer* *looks* *grounded*, and the *fabrication* is *found* *only* by the *gate*, *at* *request* *time*. The *fabricated* *citation* is the *knowledge* *version* of the *advanced* *counter*: the *model* *points* to a *document* that *is not there*, and the *pointer* is *almost* *right* (it is the *right format*, the *right shape*, the *wrong target*).
- **The *stale* *pointer*.** The *model* *cites* *doc:42*, and *doc:42* *existed* but is *superseded* (the *version* *changed*). The *citation* is *valid* (the *id* *exists*) but *stale* (the *version* *is not current*), and the *answer* is *grounded in a* *retired* document. The *failure* is the *freshness* *check*, and it is the *silent* one (the *answer* is *confident*, *cited*, and *wrong*).
- **The *seam* *between the retriever and the gate*.** The *retriever* *returns* *top-k* *documents* with *ids*; the *model* *generates* the *citations* *from* the *retrieved* *docs*; the *gate* *parses* the *citations* and *verifies* them *against* the *corpus*. If the *retriever's* *id space* and the *corpus's* *id space* *desync* (a *re-index* that *reassigned* ids, a *corpus* *refresh* that *changed* the *id* *scheme*), the *citations* *point* to the *wrong* *documents*, *silently*, and the *gate* *verifies* them *against* the *new* *ids* and *passes* the *answers* that are *grounded in* *the wrong documents*.

The *fix* is the Book I fix: *one* *identity*, *one* *meaning*, *everywhere*. The *document* *id* is *derived* from a *single* *source* (the *corpus's* *registry*, *versioned*), *echoed* by the *retriever* and the *model* and the *gate*, and *recorded* with *every* *answer* in the *log bus* (Chapter 60). The *monitor* in Chapter 60 watches for the *signature* of a *citation* *desync* — a *cited* id that is *not in the corpus* (a *fabrication*), or a *cited* id that is *superseded* (a *staleness*), or a *citation* whose *id* *does not match* the *retrieved* *doc's* id (a *seam* *slip*) — because the *desync*, like the *double-advanced* *counter*, is *silent* *by construction*. The *citation* is the *index*, and the *index* is the *seam*, and the *seam* is where the *knowledge* *bug* lives.

---

**👤 The Human Story — The Librarian, Reborn as a Gate**

The *knowledge* *boundary* is the *librarian's* *job*, *automated*, and the *analogy* is *not* *decorative* — it is the *design* *guidance*.

A *reference* *librarian* does *not* *answer* from *memory*; the *librarian* *answers* from the *collection*, and the *collection* is the *boundary*. The *librarian* *knows* more than the *collection* (the *librarian* has *read* things the *collection* *does not contain*), but the *librarian* *does not* *use* the *extra* *knowledge* *as a source*; the *librarian* *points* to the *collection*, and *declines* when the *collection* *does not* *have* the *answer* (*"I don't have that in our collection; here is where to find it"*). The *librarian's* *skill* is the *citation* (*"that is in* *volume* *X, *page* *Y"*), and the *librarian's* *decline* is the *knowledge* *decline* (*"I can only answer from our collection"*), and the *librarian's* *freshness* is the *weeding* (*removing* the *superseded* *volume*, the *stale* *document*).

The *guardrail* *knowledge* gate is the *librarian*, *at* *machine* *speed*: the *corpus* is the *collection*, the *retriever* is the *card catalog*, the *citation* is the *volume/page* *pointer*, the *freshness* *check* is the *weeding*, and the *decline-redirect* is the *librarian's* *"I don't have that; here is where to find it."* The *librarian's* *ethic* — *answer from the collection, cite the collection, decline when the collection is silent* — is the *knowledge* *policy*, *stated* *three* *thousand* *years* *ago* (the *Library of Alexandria* was the *first* *knowledge* *boundary*: the *collection* was the *boundary*, and the *librarians* *enforced* it). The *LLM* *bot* *inheriting* the *librarian's* *ethic* is *not* a *novel* *invention*; it is a *3,000-year-old* *practice*, *re-adopted*, because the *model's* *parametric* *memory* made the *librarian's* *discipline* *necessary* *again* — the *model* *is* the *over-knowing* *librarian* who *answers* from *memory*, and the *gate* is the *discipline* that *makes* the *model* *answer* from the *collection*.

---

## Cross-Links

- See [Chapter 24](book_III_ch24_rlhf-fine-tuning.md) for what fine-tuning *actually* changes (behavior, not knowledge) — the premise this chapter builds on
- See [Chapter 33](book_IV_ch33_alignment-problem.md) for the alignment that shapes the model's *default* answer behavior
- See [Chapter 54](book_VI_ch54_harm-to-policy.md) for the knowledge policy class, the cost matrix, and the knowledge-source registry
- See [Chapter 55](book_VI_ch55_scope-guardrails.md) for the 2×2 matrix this chapter's gate occupies (the top-right quadrant)
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the classifier trained to recognize knowledge violations
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for the knowledge gate as L2 in the production pipeline

## References

- Lewis, P., et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." arXiv:2005.11401. https://arxiv.org/abs/2005.11401
- Meng, K., et al. (2022). "Locating and Editing Factual Associations in GPT" (ROME). arXiv:2202.05262. (The knowledge-editing line, and its limits.) https://arxiv.org/abs/2202.05262
- De Lange, M., et al. (2023). "Knowledge Editing in Large Language Models." (The scale/relatedness limits of weight edits.) 2023.
- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The three-tier design the knowledge tier generalizes.) https://arxiv.org/abs/2510.14276
