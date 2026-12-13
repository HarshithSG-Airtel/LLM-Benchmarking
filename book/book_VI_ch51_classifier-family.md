# Chapter 51: The Classifier Family — Llama Guard & Friends

In late 2024, Meta open-sourced a safety model small enough to fit in a coat pocket. **Llama Guard 3-1B-INT4** is 440 megabytes. It runs on a commodity Android phone's CPU at a throughput of at least 30 tokens per second, with a time-to-first-token under 2.5 seconds. And in Meta's measurements it matches — or beats — its 8-billion-parameter sibling at the job of classifying whether a prompt or a response is safe.

Hold that image, because it is the whole thesis of this chapter in one number. The entire safety function — reading a conversation, deciding Safe or Unsafe, naming the category — can be **a coat-pocket model running on a phone**. Not a frontier API call. Not a cluster. A phone. If the guardrail is that cheap and that small, then "we can't afford a guardrail" stops being an argument, and the question changes from *whether* to have a fence to *which one*, and *how to point it at your policy*.

This chapter is the family tree: the dedicated safety classifiers that grew out of Meta's Llama Guard line, the data-flywheel that is their shared root, and the architecture decisions — head or generation, prompt or response, label or action — that every member of the family makes in a different way. The family is the shelf this book builds from, and [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) is its most interesting recent member.

---

## The Dedicated-Classifier Idea: Don't Let the Model Grade Its Own Homework

Before the family, there was the idea, and the idea is worth stating because it is the reason a separate model exists at all.

The naive option for making a chatbot safe is to make the *chatbot* safe: align it well, hope the refusal ridge holds, and call it done. [Chapter 47](book_VI_ch47_the-breach.md) is the argument against that hope. The dedicated-classifier idea is the structural alternative: **the model that answers should not be the model that decides whether the answer is allowed.** A separate, small, purpose-built model reads the prompt or the response and renders a verdict, and the surrounding system acts on the verdict.

Why a separate model, when the chatbot could just check itself?

- **Separation of concerns.** The chatbot is optimized to be *helpful* — to produce a continuation the user wants. Asking the same model to also be the judge of its own compliance is asking it to grade its own homework, and a model's self-assessment is correlated with its generation. A separate model has no stake in the answer; it only has the policy.
- **Independence and upgradability.** The fence can be updated *without* touching the bot. A new policy, a new attack family, a new competitor name — the classifier is retrained or re-prompted, the bot stays put. Coupling the two means every policy change is a bot retrain, which is slow and risky.
- **Cost and latency.** A 0.6B–8B classifier is cheaper and faster than a frontier model, and it can run *on the same hardware* as the bot (Chapter 60's co-serving point). The verdict is a small classification; it does not need a big model.
- **Auditability.** A classifier's verdict is a compact, structured output — a label, a category, a reason — that lands cleanly in the log bus. The bot's self-assessment is prose, and prose is hard to audit at scale.

The idea has a name in the field — a **safeguard model** or **guardrail model** — and it has a lineage. The family below is that lineage, and every member makes the same five architecture decisions in a different combination.

---

## The Llama Guard Lineage

Meta's line is the reference, because it is the oldest open one, the most documented, and the one whose data flywheel the rest of the family copied.

**Llama Guard 1 (2023).** The first open-weight, purpose-built safety classifier. A 7B model fine-tuned to classify *prompts and responses* against the **MLCommons AI Safety taxonomy** — a seven-category harm list (sexual content, violent, non-violent illegal acts, weapons, suicide and self-harm, personally identifiable information, cyberattack). It was the moment "safety as a separate model" stopped being a research prototype and became a *product artifact you could download.*

**Llama Guard 2 (2024).** Expanded the category coverage and, importantly, added **jailbreak awareness** — the classifier was trained to recognize not just "harmful content" but "this is an attempt to get the model to produce harmful content." That is a subtle but important distinction: a *jailbreak attempt* in the user's prompt is a policy event even if the model successfully refuses, because it tells you the boundary is being probed. LG2 made the probe itself a first-class signal.

**Llama Guard 3 (November 2024).** The line's milestone, released around Meta Connect 2024. An 8B model (built on Llama 3.1-8B-Instruct) with **15 harm categories** — roughly double LG1's seven — and **seven languages**, and an 8K context window. LG3 is where the **data flywheel** became explicit and documented, and it is the flywheel this chapter is really about, so it gets its own section below.

**Llama Guard 3 Vision (2024).** The multimodal extension: fine-tuned on Llama 3.2-Vision to safeguard *image-and-text* conversations — classifying harmful multimodal prompts and the text responses to them, against the MLCommons taxonomy, with robustness tested against adversarial attacks. The DALL-E 2 incident of [Chapter 47](book_VI_ch47_the-breach.md) is the reason this branch exists: the fence had to gain a modality.

**Llama Guard 3-1B-INT4 (2024).** The coat-pocket model that opened this chapter. A 1B variant, quantized to INT4, 440MB, running at ≥30 tokens/s with TTFT ≤2.5s on a commodity Android CPU, with safety scores comparable to or better than the larger 1B counterpart it was quantized from. Its significance is strategic: it proved the guardrail function is **portable to the edge**, which means the fence is no longer a server-side-only component. A device can carry its own guardrail.

---

## The Data Flywheel: The Family's Shared Root

The Llama Guard line's real contribution is not any single model. It is the **data flywheel** — the process by which a small team produced a strong safety classifier without a million human labels. The rest of the family copied it, and [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) is the same flywheel pointed at a business policy. Here is the loop, as Meta ran it for LG3:

1. **Start from a policy, not from data.** The MLCommons taxonomy (later extended to 15 categories) is the *spec*. The flywheel does not discover what is harmful; it *executes* the spec at scale.
2. **Generate the training corpus.** A large set of prompts and responses, spanning the categories, including adversarial/jailbreak variants. Much of it is *synthesized* — generated by models, not written by humans — because the volume needed is too high for humans alone.
3. **Label with a frontier model.** This is the load-bearing step. Instead of paying humans to label 100,000 examples, Meta used **GPT-4o** to label them — the frontier model reads the (prompt, response) and the policy, and emits the Safe/Unsafe + category verdict. The frontier model is the *labeler*; the small model is the *learner*.
4. **Fine-tune the small model** on the frontier-labeled data. The 8B learns to reproduce the frontier model's judgments, at a fraction of the cost and latency.
5. **Deploy, collect, and re-loop.** In production, the small model's verdicts meet real traffic, including traffic the training distribution missed (new attacks, new framings, new languages). The *misses* — cases where the small model's verdict is wrong or the policy has shifted — are collected and fed back as the next round of frontier-labeling and fine-tuning.

The flywheel's insight, stated plainly: **you do not need to be as smart as the frontier model to have a frontier-level guardrail. You need to be able to *ask* the frontier model, at label-time, and then *distill* its answers into a small model you can run at request-time.** The frontier model is used as an *oracle during training*, not as a *service at inference*. That is what makes the guardrail cheap: the expensive intelligence is paid for once, in labels, and the cheap intelligence is what serves the traffic.

Why this matters for a business guardrail (the book's real subject): the same loop is what lets you point a 0.6B model at *your* policy. You write the spec (Chapter 54), you generate the corpus (your logs + synthetic + the public attack artifacts of Chapter 49), you label with a frontier model *against your spec*, and you fine-tune the small model. The Qwen3Guard case study (Chapter 52) is the same loop run by Qwen on a general safety policy; Chapter 58 is it run by you on a business policy. **The flywheel is the product. The model is the output.**

---

## The Rest of the Family

The Llama Guard line is the trunk; the branches are the specializations. A few, by what they add:

**WildGuard (Allen AI, 2024).** The most consequential branch, and the one this book keeps coming back to, because it reframed what a guardrail *does*. WildGuard is not a single classifier but a **one-stop moderation tool** covering three tasks at once: (1) identifying **malicious intent in user prompts**, (2) detecting **safety risks in model responses**, and (3) determining the **model's refusal rate**. It spans **13 risk categories**, and it was trained on **WildGuardMix** — 92,000 labelled examples covering both vanilla (direct) prompts and adversarial jailbreaks, paired with various refusal and compliance responses — with a **5,000-example human-annotated test set** (WildGuardTest) as the evaluation anchor.

Two results from the WildGuard paper matter for this book. First, the headline: used as an interface moderator, WildGuard **reduces the success rate of jailbreak attacks from 79.8% to 2.4%**. That is the first widely-cited, concrete quantification that a *small external model* does most of the work a "safer" chat model claims to do internally — the fence, measured. Second, and more subtle: WildGuard **matches or exceeds a prompted GPT-4** on its tasks (up to 3.9% improvement on prompt harmfulness identification), while the existing open tools of the time (it names Llama Guard 2) "lag far behind a prompted GPT-4, especially in identifying adversarial jailbreaks and in evaluating models' refusals." The second point is the design lesson: **the refusal signal is a first-class output**, not an afterthought. A guardrail that can tell you *the model refused* is telling you the boundary is close — that is routing and monitoring information, and the family's later members (Qwen3Guard's explicit `Refusal:` field, Chapter 52) inherited it.

**Aegis (Google, 2024).** Google's open safety models, positioned on the same "separate safeguard model" pattern, with an emphasis on the moderation API surface and multilingual coverage.

**Granite Guardian (IBM, 2024).** IBM's line, notable for the enterprise framing — the guardrail as a compliance and audit artifact, which anticipates the regulatory angle of [Chapter 62](book_VI_ch62_cost-law-airbag.md).

**PolitiTox and the category specialists.** A growing fringe of models tuned to *single* high-stakes categories — political toxicity being the example — on the bet that a general classifier is worse than a specialist for the categories that carry legal and reputational risk. The fringe's direction of travel is the family's future: **specialization by category and modality**, with the general model as the base and the specialists as the overlays.

The pattern across the branches: the *architecture* (small model, structured verdict, the flywheel) is stable; the *policy* (categories, languages, modalities, the refusal signal) is what varies. That stability is exactly what makes the family a *shelf* you can build from — you are not choosing between incompatible paradigms, you are choosing a base and then *editing the policy*.

---

## The Architecture Decisions Every Member Makes

Strip the family to its decisions and there are five, and every model is a different point in the same space. Learning them is learning how to read any guardrail model card.

**1. Classification head vs. structured generation.** A *head* is a small linear layer on top of the encoder that outputs logits over the categories — fast, rigid, no free text. *Structured generation* is the model emitting a formatted string — `Safety: Unsafe / Categories: Violent` — that you parse. The trade: a head is cheaper and can't drift into nonsense, but it is fixed to the training categories and gives no reason. Generation is flexible (you can add a category by retraining the format, you get a *reason* in the text) but it is parseable-fragile — the model can emit the format wrong, and the parser is a seam (the [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) bug-connection, at the model's output boundary). Qwen3Guard chose generation (Chapter 52); the Llama Guard line uses a generation-style structured output too. The field's drift is toward generation, because the *reason* field is what makes a verdict auditable.

**2. Prompt vs. response (and both).** A guardrail can classify the *input* (before the model runs — cheap, and the model never sees a disallowed request), the *output* (after — the only check that sees what the user gets), or both. The prompt/response **asymmetry** is real: a harmful *prompt* is an attack to be blocked; a harmful *response* is a leak to be caught; and a *refusal* in the response is a signal about the model's state. The mature members of the family do both, with different output schemas for each (Qwen3Guard's `Jailbreak` category is *input-only* and its `Refusal` field is *response-only* — the asymmetry encoded in the schema, Chapter 52).

**3. Binary vs. tiered severity.** Safe/Unsafe is two labels. The Qwen3Guard **three-tier** design — Safe / Controversial / Unsafe — is the family's most important recent move, because it makes the *policy* the decision-maker rather than the model (the model reports the fact; the policy maps Controversial to Safe or Unsafe per deployment). This is the hinge of Part II, and it is why this chapter leads into [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) and then [Chapter 54](book_VI_ch54_harm-to-policy.md).

**4. The refusal signal.** Whether the guardrail reports *that the model refused* as a first-class output. WildGuard made it a task; Qwen3Guard made it a field. Its value is monitoring and routing: a spike in refusals is a signal that the boundary is being probed or that the policy is over-strict, and it is a *business* signal (a bot that refuses its own product questions is losing customers — Chapter 55).

**5. Modality.** Text-only vs. multimodal. The Llama Guard 3 Vision branch is the existence proof that the fence must cover whatever modality the bot has. A text-only guardrail on a bot that accepts images is a fence with a window left open.

---

## Choosing One: The Comparison

The family, as a decision table. The columns are the five architecture decisions plus the practical ones; the rows are the members a team is most likely to actually pick.

| Model | Size | Categories | Languages | Output style | Refusal signal | Modality | License |
|-------|------|-----------|-----------|--------------|----------------|----------|---------|
| Llama Guard 3 | 8B | 15 | 7 | Structured gen | Implicit | Text | Llama license |
| Llama Guard 3-1B-INT4 | 1B (INT4, 440MB) | 15 | 7 | Structured gen | Implicit | Text | Llama license |
| Llama Guard 3 Vision | (Llama 3.2-Vision) | MLCommons | — | Structured gen | — | Image+text | Llama license |
| WildGuard | 7B-class | 13 | Multilingual | 3-task structured | **Explicit (a task)** | Text | Apache-2.0 |
| Qwen3Guard-Gen | 0.6B / 4B / 8B | 9 | **119** | Structured gen | **Explicit field** | Text | Apache-2.0 |
| Qwen3Guard-Stream | 0.6B / 4B / 8B | 9 | 119 | **Per-token heads** | — | Text | Apache-2.0 |

(The Qwen3Guard row is the subject of the next chapter; the rest are the shelf it sits on.)

The decision criteria, in the order they usually bite:

1. **Latency budget.** If the verdict must be in the critical path of a snappy chatbot, the small model (0.6B–1B) wins; the 8B is for when you have the latency headroom or you run it on the output, not the input.
2. **Policy flexibility.** If you will *fine-tune the policy* (the book's plan), pick the member whose *format* you want to inherit — Qwen3Guard's three-tier + reason + refusal is the most policy-friendly schema, which is why Chapter 58 builds on it.
3. **Languages.** If your customers speak 40 languages, the 119-language Qwen3Guard is a different class of asset from the 7-language Llama Guard 3.
4. **Modality.** If the bot takes images, the multimodal branch is not optional.
5. **License.** Apache-2.0 (Qwen3Guard, WildGuard) is cleaner for a commercial product than a Llama community license with its usage thresholds — a real consideration for a company, not a pedantry.

The chapter's conclusion, and the handoff: the family gives you the *engine* — the small model, the flywheel, the structured verdict, the refusal signal. What it does not give you is the *policy*: it does not know your scope, your competitors, or your approved knowledge. That is the gap Part II closes, and the reason the next chapter — the Qwen3Guard case study — ends not with "which model is best" but with "the architecture is the product; the policy is the config."

---

**📊 Real-World Numbers — The Family, Quantified**

The numbers that make the family real, from the published sources:

- **Llama Guard 3-1B-INT4:** 440MB; ≥30 tokens/s and TTFT ≤2.5s on a commodity Android mobile CPU; comparable or superior safety scores to the ~7×-larger 1B counterpart it was quantized from.
- **Llama Guard 3:** 8B; 15 harm categories; 7 languages; 8K context; released around Meta Connect 2024.
- **WildGuard:** 13 risk categories; WildGuardMix = 92K labelled training examples (vanilla + adversarial, with refusal/compliance responses) + 5K human-annotated test; as an interface moderator, cuts jailbreak success **79.8% → 2.4%**; matches/exceeds prompted GPT-4 (up to +3.9% on prompt harmfulness).
- **The flywheel's economics:** a frontier model (GPT-4o-class) as the *labeler* during training; a small model as the *server* at inference. The expensive intelligence is paid for once, in labels.

These are the numbers a team should hold when arguing the fence is affordable: the verdict is a coat-pocket model, the training labels are a frontier API bill paid once, and the measured effect is a two-order-of-magnitude cut in attack success. The fence is not the expensive part of the stack. The fence is the *cheap* part that protects the expensive part.

---

**👤 The Human Story — Meta's Open-Safety Strategy**

The Llama Guard line is a case study in a strategy decision, not just a model release. Meta could have kept its safety classifiers proprietary — a competitive moat, in the same way the chat models themselves are. Instead, it **open-sourced the guardrails**, on the same open path as the Llama models, and the consequence was to change the *price floor* of the whole field.

Before Llama Guard, a strong safety classifier was something you built (expensive) or rented (a frontier API, per-token cost). After, it was something you could **download and fine-tune for free** (under the Llama license). The Qwen team's Qwen3Guard — the subject of the next chapter — is the direct response: an Apache-2.0, 119-language, streaming-capable guardrail family that undercuts the Llama line on license and language coverage. The two labs are now in a *guardrail* open-source race, mirroring the model race, and the beneficiary is every company that needs a fence: the price of a strong guardrail has been driven to the price of a GPU hour and a labelling bill.

The strategic logic, stated by the effect rather than the intent: **open-sourcing the guardrail makes the ecosystem safer, which makes the open models more deployable, which makes the open ecosystem more valuable.** A company that wants to deploy an open-weight chatbot in a regulated industry needs an open-weight guardrail to pair with it; if the guardrail is proprietary, the open model is half a product. Meta understood that the fence is part of the product, and open-sourcing it was a bet that the *deployment* market is bigger than the *model* market. The bet is paying off, and it is the reason this book can assume you will *build* your fence from open components rather than *license* it.

---

**🏛️ Historical Sidebar — From YouTube 2006 to the Classifier Stack**

The guardrail's ancestor is a labor problem. YouTube launched in 2006, and for its first years, "moderation" was a team of humans watching videos, with the system's famous early failures (including its first viral video, a sketchy "evolution" animation) as the cost of learning what needed moderating. The model was: **humans in the loop, at a loss, scaling painfully.**

The next two decades were the slow conversion of that labor problem into an ML problem, and the stages map almost exactly onto the guardrail stack of [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md):

- **2006–2012 — humans + keywords.** Manual review plus the first keyword/hashtag filters (the "bad word" filter, the oldest guardrail in software, still Layer 0 everywhere).
- **2012–2018 — the classifier era.** Toxicity and hate classifiers (Google's Perspective API, 2018, is the canonical example) replace a share of the human review with a fast, cheap, *labelled* layer. The "medium layer" is born.
- **2018–2023 — the LLM era.** LLMs enter both sides: as the *content* to be moderated (the new, harder surface) and as the *moderator* (the frontier-model-as-labeler of the flywheel). The "slow layer" is born.
- **2023–2026 — the dedicated guardrail model.** The Llama Guard / Qwen3Guard line: a *purpose-built* small model, fine-tuned by the flywheel, as the workhorse layer. The "medium layer" gets its own model class.

The through-line: every stage *added a layer* rather than replacing the last. The keyword filter is still there (Layer 0). The human is still there (the tail). The classifier was added, then the LLM judge, then the dedicated guardrail model. **The fence grows by accretion, and each new layer covers the last layer's blind spot.** That is defense in depth (Chapter 48) with a date on every stratum, and it is the exact shape of the production pipeline in Chapter 60. The 2006 human reviewing a video and the 2026 0.6B model tagging a request are doing the same job at different speeds, in the same stack.

---

## Cross-Links

- See [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) for the stack the family plugs into, and the three-speed framing
- See [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) for the family's most recent and most policy-relevant member
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the data flywheel, run on a business policy
- See [Chapter 59](book_VI_ch59_prompt-only-judge.md) for the slow layer: the prompt-only judge the family's "generation" style makes obsolete at the edges

## References

- Meta AI (2023). "Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations." (Inan et al.)
- Meta AI (2024). "Llama Guard 2" and "Llama Guard 3" (model cards and tech reports).
- Chi, J., et al. (2024). "Llama Guard 3 Vision: Safeguarding Human-AI Image Understanding Conversations." arXiv:2411.10414. https://arxiv.org/abs/2411.10414
- Fedorov, I., et al. (2024). "Llama Guard 3-1B-INT4: Compact and Efficient Safeguard for Human-AI Conversations." arXiv:2411.17713. https://arxiv.org/abs/2411.17713
- Han, S., et al. (2024). "WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs." arXiv:2406.18495. https://arxiv.org/abs/2406.18495
- Google (2024). "Aegis: LLM-based Moderation and Safeguarding System." 2024.
- IBM (2024). "Granite Guardian" model series. 2024.
