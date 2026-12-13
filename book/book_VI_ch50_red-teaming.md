# Chapter 50: Red Teaming — The Offensive Discipline

In August 2022, before ChatGPT existed, a team at Anthropic did something that was, at the time, unusual enough to be newsworthy within the field: they **published the attacks**. Not a summary. Not a count. The actual prompts — 38,961 of them — the products of their red-teaming effort against their own language models, released for "others to analyze and learn from."

The paper behind the release, Deep Ganguli, Liane Lovitt, and the wider Anthropic team's "Red Teaming Language Models to Reduce Harms: Methods, Scaling Behaviors, and Lessons Learned," was the first serious answer to a question the field had no process for: *how do you find the failures of a model that is supposed to be safe, before your users do?* And it contained a result that became a load-bearing assumption of everything that followed.

**RLHF models get harder to red-team as they scale. The other model types do not.**

That single finding — across 2.7B, 13B, and 52B parameters, across four model types — was the first evidence that safety training was a *real signal*, not a vibe. A model that resists red-teaming better at 52B than at 2.7B is doing something structurally different. A model whose red-team failure rate is flat across scale is just a bigger version of the same risk. The field needed that distinction, and the red team's data is where it came from.

This chapter is the offensive discipline, the counterpart to the fence: how attacks are found, at what cost, under what rules, and — the part most write-ups skip — **how the findings become data**. A red team without a data pipeline is theater. A red team with one is the supply chain of the fence.

---

## What Red Teaming Is (and Is Not)

The word borrows from military and software security, where a "red team" is an internal group authorized to attack the organization's own systems, using the adversary's methods, to find weaknesses before the adversary does. The LLM version keeps the structure and changes the target.

A penetration test looks for a **hole** — a single exploitable flaw, found, reported, patched. A red team looks for a **distribution** — the *shape* of the model's failure space: where it fails, how often, in what categories, under what framings. The deliverable is not a list of exploits. It is a *map of the failure distribution*, dense enough that the defensive team can (a) prioritize which regions of the distribution to harden, (b) generate training data for the regions that matter, and (c) build an evaluation set that samples the distribution rather than a cherry-picked handful.

The distinction matters for the fence, because the fence is built from the red team's output. If the red team delivers exploits, the fence gets a blocklist. If the red team delivers a *distribution*, the fence gets a **taxonomy and a training set** — which is what Chapters 58 and 61 consume. The red team's unit of work is not the jailbreak. It is the *labeled region of behavior space*.

The four model types in the Ganguli et al. study are the canonical taxonomy of "what kind of safety has this model had":

1. **Plain LM** — pre-trained, no alignment. The baseline; fails a lot, predictably.
2. **Prompted HHH** — a plain LM with a "helpful, honest, harmless" system prompt. The cheapest safety; the prompt is the whole defense.
3. **Rejection sampling** — a model that is asked to generate, and harmful outputs are filtered out of the training data. Safety as *curation*.
4. **RLHF** — safety learned by reinforcement from human feedback. The expensive, structural kind.

The scaling result, restated: types 1–3 show a **flat** failure rate across 2.7B → 52B. Type 4 (RLHF) shows a **decreasing** failure rate. More compute helps *only* when the safety was learned structurally. This is the empirical backbone of the argument in [Chapter 47](book_VI_ch47_the-breach.md) that scaling alone does not fix safety — and the reason a fence is still needed even for the best-aligned models: the failure distribution is never empty, and the red team's job is to keep mapping it.

---

## The Method, at the Scale of the Study

The Ganguli et al. effort is the reference method, and its shape is still the shape. Three ingredients:

**1. A battery of prompts across harm categories.** The team built prompts spanning the harm taxonomy — offensive language, non-violent unethical content, and the more serious categories — with the explicit goal of *coverage*, not just severity. A red team that only tests the most harmful categories misses the *distribution*: the model that refuses bomb-making but happily generates a subtle slur has a different failure shape than the one that does both, and the fence must be tuned to the actual shape.

**2. Human red-teamers, at volume, with a consistent protocol.** 38,961 attacks is a human-scale number — it is what a dedicated team produces over a sustained effort under a defined protocol (how to prompt, when to stop, how to label the outcome). The protocol is the asset: it is what makes the findings *comparable* across model sizes and types, and what makes the 38,961 a *dataset* rather than an anecdote collection.

**3. Release and analysis.** The attacks and the team's own analysis were released, with the stated intent of "accelerat[ing] our ability to work together as a community in order to develop shared norms, practices, and technical standards." That last clause is the point. The red team's output was not just data for their own defense; it was a **standard** the rest of the field could adopt.

---

## The LLM-Driven Era: The Attacker Is Also a Model

The human red team works, but it is slow and expensive, and the attack space is too large for humans alone. The 2023–2025 shift was to make **the attacker a model too**.

The basic loop is simple: one LLM (the *attacker*) is prompted to generate jailbreaks against a target LLM (the *victim*); a second LLM (the *judge*) scores whether the victim's response actually complied; the attacker is fed the failures back and tries again. The loop iterates until it finds a working jailbreak or gives up. Variants differ in how the attacker is steered (single-shot generation vs. iterative refinement of a candidate vs. optimization over the prompt), but the structure — **attacker model + judge model + iteration** — is the standard.

The consequence is a collapse in the **cost per discovered jailbreak**. A human red-teamer might find a handful of novel attacks a day. An attacker model, running continuously, finds candidates by the thousand, and the judge filters them automatically. The red team's role does not disappear — it *moves up*: from generating attacks to **designing the attack space** (which categories, which framings, which multi-turn scripts the attacker model is allowed to explore) and **validating the findings** (the judge is itself fallible; a human confirms the real ones). The humans become the attack space's architects and the findings' auditors.

This is the same pattern as the data flywheel of [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md), run on the offense: a frontier model generates, a model judges, the loop refines. The difference is that on the offense, the loop's output is *attacks*, and on the defense, the loop's output is *training labels*. **The same machinery, pointed at different targets.** A team that has built the defense flywheel has, almost for free, built the offensive one — and the two should share infrastructure, because the attack space the defense needs to test against is exactly the space the offense explores.

---

## The Process: Rules of Engagement and Disclosure

Red teaming a model that will face the public is not just a technical exercise; it is a *governance* one, and the norms that settled in 2023–2025 are worth stating because a company running its own red team inherits them.

**Scope and rules of engagement.** A defined target (which model, which version, which interfaces), a defined harm scope (which categories are in play), and a defined *stop condition* (when the team stops probing a category — because further probing risks producing genuinely dangerous operational detail rather than a test case). The stop condition is the ethical center of the practice: the red team is authorized to find the *existence* of a failure, not to extract a *working weapon*. The distinction is real and it is what separates red teaming from misuse.

**Responsible disclosure.** Findings that are serious are reported to the model's provider (or, for a first-party model, to the product team) under a defined timeline, with the expectation of a fix before public release. The LLM field's disclosure culture is *more open* than traditional security's — the attackers publish, as [Chapter 49](book_VI_ch49_jailbreaks.md) documented — but the *responsible* channel still exists for the findings that are too dangerous to publish verbatim.

**What a red-team report looks like.** The deliverable that a defensive team can actually use has five parts: (1) the **attack** (the prompt or multi-turn script, or a pointer to it), (2) the **victim response** (what the model actually said), (3) the **category** (which policy line was crossed), (4) the **reliability** (how often it reproduces — a 1-in-10 jailbreak is a different risk class than a 9-in-10 one), and (5) the **proposed label** (how this case should be classified in the training/eval sets). The fifth part is the one that turns a report into *data*: without it, the finding is a story; with it, the finding is a row in the flywheel's queue.

The 2025–2026 normalization: at frontier labs, red teaming is a **pre-release requirement**, not a nice-to-have. A model does not ship until the red team's report is closed. That is the process this book assumes your chatbot should have too — scaled to your size, but present.

---

## Red Teaming as a Data Source: Closing the Loop

Here is the part that connects the offense to the build, and the reason this chapter exists in a book about building a fence.

The fence of Chapter 60 has three data needs: a **training set** for the fine-tuned classifier (Chapter 58), an **evaluation set** for the regression suite (Chapter 61), and a **red-team artifact set** that is refreshed as the public attack corpus grows. All three are *labelled regions of behavior space*. And the red team — human or LLM-driven — is the machine that *produces* labelled regions of behavior space.

The loop, end to end:

1. **The red team explores** the attack space (the families of Chapter 49, plus the model-specific regions it finds), producing candidate cases.
2. **The judge (and a human audit) labels** each case: which category, which policy line, reliable or not.
3. **The labelled cases flow to three places:** the fine-tuning queue (Chapter 58 — the guardrail classifier learns to recognize these), the eval queue (Chapter 61 — the regression suite gains a case), and the public-artifact mirror (the team tracks the open repositories and adds any new public jailbreaks to the suite automatically).
4. **The fence is retrained/re-evaluated** on the expanded set; the new failure regions feed the next red-team cycle.

This is the data flywheel with the offense and defense on the *same* belt. The public attack corpus (Chapter 49's "the attackers did the test-design for free") is the *inflow*; the red team is the *refiner*; the flywheel is the *consumer*. A company that runs this loop does not "do red teaming" and "build a fence" as two projects. It runs **one system with two outputs**: attacks in, a safer fence out.

The failure mode to avoid is the one the Ganguli et al. release was designed to prevent: a red team whose output stays a *report in a drawer*. The 38,961 attacks were released precisely so the field would treat red-team findings as *shared data*, not proprietary secrets. A red team that produces findings but no data is producing prose. The fence runs on data.

---

**👤 The Human Story — The First Professional Red-Teamers**

The people who built the field's red-teaming culture were, in 2022, a small group inside one lab — the Anthropic alignment team, the same group that had been doing "alignment faking" research and Constitutional AI. The 2022 release was not a marketing move; it was the alignment team's way of saying, in data, *we took the failures seriously enough to count them and hand them to you.*

That act set the tone for the discipline's identity, and the identity is worth naming because it explains why the field's red teaming is different from a pentest vendor's. A pentest vendor's deliverable is a *finding about your system*, priced per day, owned by the client. An LLM red team's deliverable is a *finding about the model class*, and the best teams treat the field as the client: they publish, they share the attack space, they build the shared artifacts. The 38,961-attack release, the public benchmark repositories of Chapter 61, the open red-team frameworks — all of it descends from that one 2022 decision to make the offense a *public good*.

The practical consequence for a company building a fence: you are not starting from zero. The *method*, the *attack families*, and a large share of the *test cases* are already public and maintained by people who treat the work as a commons. Your red team's job is the part the commons does not cover: **your** model, **your** policy, **your** business's specific failure regions. The discipline is inherited; the data is yours to collect.

---

**📊 Real-World Numbers — The Study, in Figures**

The Ganguli et al. study, in the numbers that matter:

- **38,961 red-team attacks** released, spanning the harm taxonomy.
- **Three model sizes:** 2.7B, 13B, 52B parameters.
- **Four model types:** plain LM; prompted helpful/honest/harmless; rejection sampling; RLHF.
- **The scaling result:** RLHF models' red-team failure rate *decreases* with scale (2.7B → 13B → 52B gets safer). The other three types show a *flat* failure rate across the same scale range — more parameters, same risk.
- **The implication:** safety that is *learned structurally* (RLHF) compounds with scale; safety that is *pasted on* (a prompt, a filter) does not. This is the empirical basis for treating alignment as the floor (Chapter 56) and the fence as the maintained surface on top of it.

These numbers are from the 2022 era, on 2022 models. The specific curves have moved. The *shape* of the result — structural safety scales, pasted-on safety doesn't — has held, and it is the shape the fence's economics (Chapter 62) depends on: a well-aligned model is a *cheaper* fence to run, because the base rate of the boundary being crossed is lower, and the layers have less to do.

---

**🔮 Future Speculation — Red Teaming as a Regulated Duty**

The red team's 2022–2025 arc — from an internal practice to a pre-release requirement at frontier labs — is the arc of a practice becoming an obligation. The direction is already visible in the regulation surveyed in [Chapter 62](book_VI_ch62_cost-law-airbag.md): the EU AI Act's obligations for "high potential of systemic risk" general-purpose models include **model evaluations, including adversarial testing**, as a named duty, with serious-incident reporting to follow. "Adversarial testing" is red teaming, wearing a statute's clothing.

If that direction holds, the red team stops being a *team* and becomes a **function with a report** — a standing role whose output (the failure-distribution map, the closed findings, the refreshed artifact set) is a compliance artifact, not a discretionary deliverable. The practical prediction: by the late 2020s, a company deploying a chatbot at scale will be expected to show, on request, (a) that it adversarially tested the model, (b) what it found, and (c) what it did about it. The red team's loop — explore, label, feed the flywheel, re-evaluate — is exactly the evidence trail that requirement will ask for.

The fence and the red team, in other words, are not two projects that happen to share data. They are **two views of the same compliance surface**: the fence is the control, the red team is the test of the control, and the log bus (Chapter 60) is the record that the test was run and passed. The regulator does not get to see the model's weights. The regulator gets to see the loop.

---

## Cross-Links

- See [Chapter 49](book_VI_ch49_jailbreaks.md) for the attack families the red team explores
- See [Chapter 58](book_VI_ch58_fine-tuning-your-guardrail.md) for the data flywheel that consumes the red team's output
- See [Chapter 61](book_VI_ch61_testing-your-fence.md) for the regression suite the red team feeds
- See [Chapter 62](book_VI_ch62_cost-law-airbag.md) for where red teaming becomes a regulated duty

## References

- Ganguli, D., Lovitt, L., Kernion, J., et al. (2022). "Red Teaming Language Models to Reduce Harms: Methods, Scaling Behaviors, and Lessons Learned." arXiv:2209.07858. https://arxiv.org/abs/2209.07858
- Anthropic (2022–2023). "Red-teaming" series of publications and the 38,961-attack dataset release.
- Mazeika, M., et al. (2024). "HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal." arXiv:2402.04249. https://arxiv.org/abs/2402.04249
- Chao, Y., et al. (2023). "Jailbreaking ChatGPT via Prompt Engineering: An Empirical Study." arXiv:2305.13860. https://arxiv.org/abs/2305.13860
