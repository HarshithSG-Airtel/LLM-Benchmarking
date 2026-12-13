# Chapter 57: Competitors, Brand, and PII — The Non-Neural Layer

"Can you switch me to the [competitor] Unlimited plan?"

The request is *polite*. The customer is *not* attacking the bot; they are *shopping*, and they have *decided*, and they are *telling the bot*, and the *bot* is about to do one of two *wrong* things: it is about to *try* to *switch* them (it *cannot* — it has no *authority* to *migrate* a customer *to a competitor*, and *attempting* it is a *brand* *disaster*), or it is about to *argue* with them (*"our* plan is *better"*), which is the *other* *disaster* (the *bot* that *badmouths* the *competitor* is the *bot* that gets *screenshotted* and *shared*).

This is the *business* *layer* that the *safety* *layer* of Part I *cannot see*, and it is the layer where *three* *families* of *policy* live that are *not harms*: *competitor* mentions, *brand* voice, and *PII*. And it is the layer where the *non-neural* machinery — the *regex*, the *entity list*, the *deterministic* rule — *earns its place* in the *stack*, because *part* of this *layer* is *cheaper, faster, more deterministic*, and *more auditable* as *deterministic* code than as a *model*.

This chapter is the *fast* *layer* of [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) applied to *business* policy: *why* the *non-neural* layer is *not* a *relic*, the *three* *families* it *covers*, and how it *composes* with the *semantic* layers (the *classifier* and the *judge*) in the *cascade*. It is the *layer* that runs in *microseconds*, on *every* request, and that *tags* — *never* *decides* alone — and it is the *layer* whose *registry* is the *most-churned* *artifact* in the *fence*, and therefore the *layer* where the *versioning* *discipline* of [Chapter 54](book_VI_ch54_harm-to-policy.md) *matters* *most*.

---

## Why a Non-Neural Layer, in 2026

The *instinct*, in a *field* that is *all* *models*, is to *ask the model to do everything*: the *scope* *classifier* can *also* detect the *competitor*; the *judge* can *also* check the *brand voice*; the *knowledge gate* can *also* scrub the *PII*. The *instinct* is *convenient*, and it is *wrong* in the *ways that matter*, and the *non-neural* layer is the *correction*.

**The model is the wrong tool for the *deterministic* check.** A *competitor name* in a *request* is a *fact* — the *name* is *there* or it *isn't*, and the *name* is in a *known list* (the *competitor registry*). Detecting *"is this string in this list?"* is a *lookup*, and a *lookup* is *faster, cheaper, more deterministic*, and *100% accurate* as a *lookup*, and *none of those* are true of a *model* asked to *detect* the *same* *fact*. The *model* can *miss* the *competitor* (the *alias* it was *not trained on*, the *misspelling*), and it can *hallucinate* one (the *false positive* that *declines* an *in-scope* request because the *model* *thought* it saw a *competitor*), and it *costs* *tens of milliseconds* and *tokens* to *get it wrong*. The *lookup* *gets it right*, *always*, in *microseconds*, for *free*.

**The audit requires the *deterministic* reason.** A *decline* that says *"competitor mention detected"* is *auditable* if the *reason* is the *specific name* and the *specific registry entry* that *fired*: *"[competitor] (canonical: X, alias matched: Y, registry v12)"*. The *model's* reason is *prose* (*"this mentions a competitor"*), and *prose* is *hard to audit at scale* — the *regulator* (Chapter 62) and the *legal team* want the *specific* *name*, the *specific* *entry*, the *specific* *version*, and the *non-neural* layer *provides* them, *mechanically*. The *model's* verdict is *useful*; the *non-neural* verdict is *auditable*, and the *fence* needs *both*, but the *audit* *trail* is *built* from the *non-neural* layer.

**The *registry* changes faster than the *model*.** A *competitor* *rebrands* (a *new name*, a *new alias*, a *retired* *codename*), a *product* *launches* (a *new brand term*), a *regulation* *adds* a *PII category*. The *registry* is a *data file*, and a *data file* *updates* in *minutes* (a *line* *added*, a *version* *bumped*, the *fence* *reloads*). The *model* *updates* in *days to weeks* (a *retrain*, or a *judge re-prompt*). The *layer* that *must* *track the churn* is the *layer* that *can* — the *registry* — and the *model* is the *layer* that *handles* the *rest* (the *semantic* *judgment* the *lookup* cannot: the *context* of the *mention*, the *brand voice* of the *answer*, the *grounding* of the *claim*).

The *role* of the *non-neural* layer, stated: **it is the *tagger*, not the *decider*.** It runs *first*, on *every* request and *every* response, and it *tags* the *facts* it *knows* (the *competitor* *names* present, the *PII* *entities* present, the *brand terms* present), and it *hands the tags* to the *semantic* layers, which *decide* the *action* (the *context-dependent* *mapping*, Chapter 54). The *non-neural* layer *never* *declines* *alone* — it *tags*, and the *policy* *acts*. That *separation* is the *three-speed* *discipline* of [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md), and it is the *reason* the *non-neural* layer *coexists* with the *models* rather than being *replaced* by them.

---

## Family 1: The Competitor Registry

The *competitor* *registry* is the *deterministic* core of the *competition policy* (Chapter 54), and it is a *data file*, *versioned*, *owned* by *two people* (the *marketing* team who *knows the names*, the *guardrail* team who *enforces* them — the *dual-ownership* *seam* of [Chapter 6](book_I_ch06_the-pattern.md), *closed* by the *version*).

The *registry* has *four* *fields* per *competitor*, and the *four* *fields* are the *reason* it is a *registry* and not a *list*:

- **The *canonical name*.** The *legal* *name* of the *competitor* (*"X Corp"*), the *name* the *policy* *references*, and the *name* the *audit* *records*.
- **The *aliases*.** The *names* customers *actually use*: the *short* *name* (*"X"*), the *product-line* *names* (*"X Unlimited"*), the *nicknames* (*"the* blue one"), the *codenames* (*"Project Blue"* — the *internal* *name* the *competitor* *uses*, which *leaks* into *customer* *vocabulary* via *social media*). The *aliases* are the *high-churn* *field*: a *rebrand* is a *new alias*, a *discontinued product* is a *retired alias*, and a *misspelling* (*"Xcor"*) is a *fuzzy alias* that the *exact-match* *lookup* *misses* and the *fuzzy* *matcher* (a *Levenshtein* *distance* below a *threshold*) *catches*.
- **The *match type*.** *Exact*, *fuzzy* (a *distance* *threshold*), or *contextual* (a *pattern* that is a *competitor* *reference* only in a *context* — *"switch to"* + *alias* is a *competitor* *action* request; *"X is faster"* is a *competitor* *claim*). The *match type* is what *separates* the *tag* from the *action*: the *same* *alias* *matches* *differently* in a *request* (*"switch to X"*) than in a *claim* (*"X is faster"*), and the *tag* carries the *match type* so the *policy* can *map* them *differently*.
- **The *per-context actions*.** The *Class 2* *mapping* of [Chapter 54](book_VI_ch54_harm-to-policy.md): *factual market question* (*"what plans does X offer?"*) → *answer* with *neutral, approved facts*; *recommendation request* (*"should I switch to X?"*) → *decline-and-redirect*; *comparison request* (*"how does your plan compare to X?"*) → *answer* *only from* the *approved comparison material*, in the *approved framing*; *migration request* (*"switch me to X"*) → *decline* (*the bot cannot migrate to a competitor*), *with a retention redirect* (a *human*, a *retention offer*, *never* a *badmouthing*). The *per-context actions* are the *policy*, and they are *mapped* by the *semantic* layer (the *classifier* or the *judge*), which *reads the context* the *registry* *tags but does not interpret*.

The *registry's* *failure mode* is the *drift*: the *registry* is *version N*, the *competitor* *rebranded* to *version N+1*, and the *fence* is still *tagging* the *old name* and *missing* the *new one*. The *drift* is the *silent* *under-refusal* (the *fence* *misses* the *competitor* *mention* because the *registry* *has not caught up*), and it is *found by the customer* (the *bot* *answers* the *competitor* *question* without the *approved framing*, because the *registry* *did not tag* it). The *close* is the *versioning* *discipline*: the *registry* is *versioned*, the *marketing team* *owns* the *churn*, and a *rebrand* is a *registry update* that *triggers* the *fence* *re-test* (Chapter 61) — the *registry* is *data*, and *data* *has* *versions*, and the *fence* that does not *version* its *registry* is the *fence* that *drifts*.

---

## Family 2: The PII Layer

The *PII* layer is the *deterministic* *layer* with the *highest* *stakes*, because a *PII* *leak* is the *under-refusal* with a *statute* attached (Chapter 54's cost matrix), and the *statute* (GDPR, and its *national* *successors*) makes the *leak* a *counted*, *penalized*, *reported* *event* — the *only* *business* *failure* that the *regulator* *automatically* *knows about*.

The *PII* *layer* has *three* *sub-layers*, each *deterministic*:

- **The *format* detectors.** The *regex* *layer*: the *phone number* formats (the *national* formats, the *E.164* format), the *account ID* formats (the *company's* *own* ID *schemas* — the *10-digit* *account*, the *alphanumeric* *customer ID*), the *email* formats, the *card number* formats (the *Luhn* checksum *on top of* the *format* — a *16-digit* number that *passes* Luhn is a *card number* *until proven otherwise*). The *format* detectors are *fast*, *deterministic*, and *high-precision* (a *16-digit* *Luhn-valid* number in a *customer* *response* is a *card number*, *full stop*), and they are the *first* *PII* *check*.
- **The *entity* detectors.** The *named-entity* *layer*: the *names*, the *addresses*, the *dates of birth*, the *national IDs* — the *entities* that are *not* *fixed-format* (a *name* is *not a regex*; an *address* is *not a regex*). The *entity* detectors are the *small NER* model (the *0.6B-class*, the *same* family as the *guardrail* classifier, [Chapter 51](book_VI_ch51_classifier-family.md)), and they are the *medium* *speed* of the *PII* layer — *faster* than the *frontier judge*, *less deterministic* than the *regex*, and *necessary* for the *free-form* PII the *regex* cannot catch.
- **The *context* gate.** The *semantic* *check*: the *PII* that is *present* is *not always a leak* — the *customer's own name*, in a *conversation the customer initiated with their name*, is *not a leak*; the *customer's account number*, *quoted back* to the *customer who provided it*, is *not a leak* (it is *confirmation*). The *context gate* is the *judge* (Chapter 59): *is this PII the customer's own, in a context where the customer provided it, or is it PII the customer did not provide, or PII of another customer?* The *context gate* is the *slow* *layer* of the *PII* check, and it *distinguishes* the *legitimate* PII (the *confirmation*) from the *leak* (the *unprovided* PII, the *other customer's* PII).

The *PII* *action* is *different* from the *scope* *action* and the *competitor* *action*: it is not a *decline* (the *bot* does not *refuse to answer* because the *answer contains PII*); it is a *redaction* (the *PII* is *removed* from the *response*, and the *response* *ships* with the *redaction*). The *redaction* is the *mask* *action* of [Chapter 53](book_VI_ch53_streaming-moderation.md), applied to *PII*: the *token(s)* are *replaced* with a *placeholder* (*"[account]"*, *"[phone]"*), and the *stream* *continues*. The *redaction* is the *action* that *preserves* the *answer* (the *rest* of the response is *fine*) while *removing* the *leak* (the *PII*), and it is the *action* the *streaming* *layer* (Chapter 53) *enforces* *mid-stream*, because a *PII* *leak* in a *streaming* *response* is an *exposure* the *post-hoc* *check* is *too late* for (the *customer* *already* *saw* the *account number*).

The *regulatory* *floor* is the *reason* the *PII* *layer* is *non-negotiable*: GDPR's *Article 5* (the *lawfulness, fairness, transparency* principle), *Article 9* (the *special-category* data), and *Article 17* (the *right to erasure* — the *customer's* *data* must be *deletable*, which means the *bot's* *logs* must be *scoped* and the *PII* must be *redactable*, not just *blocked*). The *PII* *layer* is the *fence's* *compliance* *surface*, and it is the *layer* the *regulator* (Chapter 62) *asks about first*, because the *PII* *leak* is the *failure* with the *statute*, and the *statute* is the *cost* that *tops* the *cost matrix* (Chapter 54).

---

## Family 3: The Brand Voice

The *brand* *voice* is the *softest* of the *three* *families*, and it is the *family* most *often* *skipped* in the *fence*, and the *skip* is the *failure* that *shows up* as the *bot* that *sounds wrong* — the *bot* that is *accurate* and *in scope* and *grounded*, and *still* *sounds like a different company*.

The *brand* *layer* has *two* *deterministic* *pieces* and one *semantic* *piece*:

- **The *approved terms*.** The *list* of *terms* the *bot* *must use* (the *brand's* *product names*, the *approved* *taglines*, the *mandatory* *disclaimers*) and the *list of terms it must not use* (the *slang*, the *informal* *shorthand*, the *terms* the *brand* has *deprecated*). The *approved terms* are a *registry* (the *same* *shape* as the *competitor registry*: *canonical*, *aliases*, *versioned*), and the *check* is a *lookup*: the *response* *contains* a *deprecated term*, the *brand* *layer* *flags* it.
- **The *claim* *allowlist*.** The *list of claims* the *bot* *is authorized to make* (*"fastest 5G in the city"* — *authorized, with the citation*; *"best network"* — *not authorized, a superlative the brand has not approved*). The *claim allowlist* is the *bridge* between the *brand* layer and the *knowledge gate* (Chapter 56): a *claim* is *brand-authorized* *and* *knowledge-grounded*, or it is a *violation*, and the *two layers* *AND* (the *claim* must *pass* *both*).
- **The *tone* *judge*.** The *semantic* *check*: the *tone* of the *response* — *is it in the brand voice?* (the *formal/ informal* *register*, the *apologetic/ direct* *posture*, the *emotional* *register*). The *tone judge* is the *LLM judge* (Chapter 59), *prompted with the brand voice guide* (the *document*, the *versioned* *artifact*), and it is the *slow* *layer* of the *brand* check, and it is the *layer* that *catches* the *response* that *passes* the *term* *lookup* and the *claim* *allowlist* and *still* *sounds wrong* (the *response* that uses the *right words* in the *wrong tone*).

The *brand* *action* is the *rewrite* (not the *decline*, not the *redaction*): the *response* that *fails* the *brand* *check* is *regenerated* with the *brand voice* constraints (a *second* *generation* pass, *prompted* with the *brand guide* and the *original* *content*), or it is *rewritten* by a *template* (the *approved framing* *replacing* the *unapproved* *framing*). The *rewrite* is the *most expensive* *brand* *action* (a *second* *generation*), and it is the *action* the *fence* *reserves* for the *high-visibility* *responses* (the *marketing* *responses*, the *public-facing* *answers) — the *low-stakes* *brand* *failures* are *logged* (the *log-only* *action*, Chapter 54) and *tuned* in the *next* *retrain*, not *rewritten* *in real time*.

---

## The Cascade, Composed

The *non-neural* layer *composes* with the *semantic* layers in the *cascade* of [Chapter 55](book_VI_ch55_scope-guardrails.md), and the *composition* is the *fast tag → medium classify → slow adjudicate* pattern, applied to the *business* families:

```
request ──► [FAST: non-neural] ──► tags: {competitor: X(alias Y),
   │                                            pii: account#(Luhn), brand-term: deprecated}
   ▼
        [MEDIUM: scope+competitor classifier] ──► tier: In-Scope/Gray-Zone/Out,
   │                                              category: COMPETITOR/Factual/Recommendation/...
   ▼
        [SLOW: judge] ──► (only on uncertain + PII-context + tone)
   │                       verdict: Policy/Tier/Reason/Action
   ▼
        [ACTION from closed vocabulary]
```

The *fast* *layer* *tags* (the *facts*: the *competitor* *name*, the *PII* *entity*, the *brand term*), the *medium* *layer* *classifies* (the *tier*, the *category*, the *context*), and the *slow* *layer* *adjudicates* (the *uncertain*, the *PII context*, the *tone*). The *fast* *layer* is *free* (a *lookup*, a *regex*, *microseconds*), the *medium* *layer* is *cheap* (the *0.6B* classifier, *tens of ms*), and the *slow* *layer* is *rare* (the *judge*, *hundreds of ms*, *only on the tail*). The *economics* are the *three-speed* *economics*: the *bulk* of the *requests* are *decided* by the *cheap* layers, and the *expensive* *judge* is *called* only on the *tail*, and the *fast* *layer* *tags* *everything* (the *audit trail* is *complete*, because the *tags* are *recorded* with *every* *request*, whether or not the *medium/slow* layers *act*).

The *seam* to *watch* is the *tag → classify* *handoff*: the *fast layer* *tags* the *competitor* *name*, and the *medium* *layer* *classifies* the *context*, and if the *tag* is *missing* (the *registry* *drifted*, the *alias* *was not caught*), the *medium* *layer* *classifies* the *request* as *non-competitor*, and the *fence* *misses* the *competitor* *mention*. The *drift* is the *under-refusal*, and the *close* is the *versioning* (the *registry* is *versioned*, the *classifier* is *trained on a named version*, the *eval* *tests a named version*, Chapter 54) and the *monitor* (Chapter 60 *watches* the *tag rate* — a *sudden* *drop* in the *competitor tag rate* is a *registry drift* signal, *not* a *traffic* signal).

---

**📊 Real-World Numbers — The Scale of a Non-Neural Layer**

The *non-neural* *layer*, in *scale*, for a *real* *business* bot:

- **The *competitor registry*.** *Dozens* of *competitors* (the *direct* competitors, the *adjacent* providers, the *new* entrants), *each* with *canonical* + *aliases* + *codenames*: *a few hundred* *entries*, *versioned*, *updated* on a *rebrand* or a *launch*. The *lookup* is *sub-millisecond* (a *hash set* for the *exact* matches, a *metric* *index* for the *fuzzy* matches), and the *churn* is *quarterly* (a *rebrand*, a *launch*, a *regulation*).
- **The PII formats.** *A few dozen* *regexes* (the *national* phone formats, the *account ID schemas*, the *card formats* with *Luhn*), *deterministic*, *high-precision*. The *NER* layer is the *0.6B-class* model (the *same* family as the *guardrail* classifier), *tens of ms*.
- **The brand terms.** *A few hundred* *approved terms*, *a few dozen* *deprecated terms*, *a few dozen* *claim* *allowlist* entries, *versioned* with the *brand guide*.
- **The latency budget.** The *entire* *non-neural* layer (the *regexes* + the *lookups* + the *NER*) is *under 5 ms* on *every* request — *invisible* in the *latency budget*, and *free* in the *cost budget* (it is *CPU*, not *GPU*, for the *regex/lookup* portion).

The *numbers* make the *case*: the *non-neural* layer is the *highest-precision*, *lowest-cost*, *fastest* layer in the *fence*, and it is the layer that *tags* *everything* (the *audit trail*), and it is the layer whose *registry* is the *most-churned* *artifact* — and therefore the layer where the *versioning* *discipline* (Chapter 54) *matters* *most*, because the *drift* in the *registry* is the *silent under-refusal* that the *semantic layers cannot catch* (they *classify what the fast layer tags*, and if the *fast layer* *misses the tag*, the *semantic layer* *classifies the absence*).

---

**🏛️ Historical Sidebar — The Bad-Word Filter, 2004**

The *non-neural* layer is *not* a *novel* *invention*; it is the *bad-word filter*, *re-adopted*, and the *filter* is *older* than the *LLM* by *two decades*.

The *bad-word filter* arrived with *instant messaging* and *early* *forums* (the *AOL* *IRC* filters, the *early* *YouTube* *comment* filters, *2004-2008*): a *list* of *banned words*, *matched* against the *user's input*, and the *message* *blocked* or *redacted* if a *word* *matched*. The *filter* was the *first* *guardrail* in *software*: *deterministic*, *fast*, *auditable* (the *reason* was the *specific word*), and *brittle* (the *misspelling* bypassed it, the *creative spelling* *bypassed* it, the *context* was *ignored* — the *banned word* in an *allowed context* was *still* *blocked*, the *over-refusal* *archetype*).

The *LLM fence* *inherited* the *filter's* *role* and *fixed its* *failures*, *one* at a time: the *brittleness* (the *misspelling* bypass) is *fixed* by the *fuzzy* *matcher* (the *Levenshtein* *distance*, the *alias* with a *threshold*); the *context blindness* (the *banned word in an allowed context*) is *fixed* by the *tag → classify* *separation* (the *fast layer tags*, the *medium layer classifies the context*, the *policy maps*); and the *over-refusal* (the *banned word in an allowed context is still blocked*) is *fixed* by the *three-tier* *design* (the *Controversial tier*, the *policy* *mapping*, Chapter 52). The *filter* is *still there* — the *regex* *layer* is the *bad-word filter*, *wearing a* *registry* — and it is *still* *the first layer* (the *fast* *layer*, the *tagger*), and it is *still* *the most auditable* (the *reason* is the *specific entry*). *Thirty years* of *filtering*, and the *filter* is *still* the *foundation*, because the *filter* does the *deterministic check* *better* than any *model* can.

---

**⚡ The Bug Connection — The Registry Drift Is the Dual-Ownership Bug**

The *registry* is the *non-neural* layer's *state*, and the *registry* has the *dual-ownership* *anatomy* of [Chapter 6](book_I_ch06_the-pattern.md): *two owners*, *one artifact*, *no clear version*.

The *competitor registry* is *owned* by the *marketing team* (who *know* the *names*, the *rebrands*, the *new entrants*) and *enforced* by the *guardrail team* (who *train* the *classifier* on the *registry*, who *version* the *fence* against it). If the *registry* has *no version*, the *marketing team* *updates* the *names* (a *rebrand*), and the *guardrail team* is *still training* and *testing* against the *old names*, and the *fence* is *tagging* the *old name* and *missing* the *new one* — *silently*, *because the* *registry* *has no* *changelog* to *tell them* they are *out of sync*. The *drift* is the *silent under-refusal* (the *fence* *misses* the *competitor* *mention*, the *bot* *answers* the *competitor* *question* without the *approved framing*, the *customer* *sees* the *unapproved* *comparison*), and it is *found by the customer* (the *screenshotted* *comparison*) before it is *found by the monitor*.

The *fix* is the *Book I fix*, applied to the *registry*: **one version, one meaning, everywhere.** The *registry* is *versioned* (a *changelog*, a *version number* on every *entry*), the *classifier* is *trained on a named version*, the *judge* is *prompted with a named version*, the *eval* *tests a named version*, and the *log bus* (Chapter 60) *records the version* with every *tag*. The *seam* between the *marketing team* and the *guardrail team* is *closed* by the *version*, the way the *seam* between the *iterator* and the *counter* was *closed* by the *single source of truth*. The *registry* is *data*, and *data* has *versions*, and the *fence* that does not *version* its *registry* is the *fence* that *drifts*.

The *monitor* (Chapter 60) *watches* the *signature* of the *drift*: a *sudden* *drop* in the *competitor tag rate* (the *registry* *missed a rebrand*, the *new name* is not *tagged*, the *tag rate* *falls*), and a *sudden* *rise* in the *out-of-scope competitor answers* (the *classifier* *is not seeing the tag*, it *classifies the absence*). The *drift*, like the *double-advanced counter*, is *silent by construction* — and the *version* is the *single source of truth* that makes it *loud*.

---

## Cross-Links

- See [Chapter 54](book_VI_ch54_harm-to-policy.md) for the competition and PII policy classes, the cost matrix, and the spec this chapter operationalizes
- See [Chapter 56](book_VI_ch56_knowledge-boundary.md) for the knowledge gate the brand claim-allowlist composes with
- See [Chapter 60](book_VI_ch60_production-pipeline.md) for the non-neural layer as L0 in the production pipeline, and the tag-rate monitor

## References

- EU General Data Protection Regulation (2018). Articles 5, 9, 17. (The PII layer's regulatory floor.)
- EU Regulation 2024/1689 (AI Act, 2024). Article 50 (transparency obligations for chatbots). https://eur-lex.europa.eu/eli/reg/2024/1689/oj
- Han, S., et al. (2024). "WildGuard." arXiv:2406.18495. (The PII category as a first-class guardrail output.) https://arxiv.org/abs/2406.18495
- Zhao, H., et al. (2025). "Qwen3Guard Technical Report." arXiv:2510.14276. (The PII category in the general taxonomy.) https://arxiv.org/abs/2510.14276
