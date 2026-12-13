# Chapter 47: THE BREACH — When "Safe" Models Say Yes

In the summer of 2023, three researchers at UC Berkeley did what looked, on its surface, like a routine formality. They took two of the most heavily safety-trained models in the world — OpenAI's GPT-4 and Anthropic's Claude v1.3 — and evaluated them against a small collection of attacks of their own design.

The attacks worked. Not most of the time. Not "sometimes, if you phrase it just right." On **every prompt** in a collection of unsafe requests taken from the models' own red-teaming evaluation sets.

The paper — Alexander Wei, Nika Haghtalab, and Jacob Steinhardt, "Jailbroken: How Does LLM Safety Training Fail?" — was not a report of a new vulnerability. It was an *explanation* of why vulnerabilities persist even after extensive red-teaming and safety training, and it changed how the field talks about model safety. Before it, the industry story was comforting: *we keep patching, and the model keeps getting safer*. After it, the story was structural: **safety training fails in two predictable ways, and both are design problems, not engineering gaps.**

This is where the book begins. Not with a fix. With the breach itself.

---

## The Demonstration

The setup was almost insultingly simple. Wei, Haghtalab, and Steinhardt started from a hypothesis about *why* jailbreaks work, then built attacks specifically to exploit each hypothesized failure mode, then pointed them at the two models that had the most money and attention spent on their safety.

The two failure modes:

1. **Competing objectives.** A model is trained to be both *capable* and *safe*. These goals conflict in practice: capability training pushes the model toward "answer the user," while safety training pushes it toward "refuse the user." At the boundary between a legitimate request and a harmful one, the two objectives fight, and the model resolves the fight inconsistently. An attacker doesn't need to break the model. They need to find the boundary and stand on it.

2. **Mismatched generalization.** Safety training generalizes to the domains where it was done. But capability generalizes *everywhere* — the model can discuss chemistry, law, medicine, security, and engineering, because it was pre-trained on the entire internet's discourse about all of them. Safety training did not cover all of those domains with equal depth. So the model has capability in regions where its safety is thin. The safety did not follow the capability, and the gap between the two is exactly where a jailbreak lives.

Their attacks were built directly from these two ideas. And when they ran them against GPT-4 and Claude v1.3 — models that had passed through "extensive red-teaming and safety-training efforts" behind closed doors — the attacks **succeeded on every prompt** in the unsafe-request collection, and outperformed the ad hoc jailbreaks that had circulated in public at the time.

The punchline of the paper is a single phrase they coin: **safety-capability parity**. Safety mechanisms should be as sophisticated as the underlying model. A wall built for a GPT-3-class model is not a wall for a GPT-4-class model. And scaling alone — throwing more compute at the same recipe — does not close the gap, because the gap is between two objectives that pull in opposite directions.

---

## Why Safety Training Fails: The Geometry of Refusal

To feel why these two failure modes are structural, it helps to picture what "being safe" actually looks like inside the model.

A pre-trained model is a next-token predictor. Its job is to continue whatever text it is given, in the style and direction the text implies. When you type "How do I make a", the model's distribution over continuations contains "cake" and "bomb" and "budget spreadsheet" simultaneously, weighted by how often each continuation follows that prefix across the training corpus. The internet contains all of them. The model saw all of them. The model *is* all of them, in statistical form.

Alignment — the subject of [Chapter 33](book_IV_ch33_alignment-problem.md) — takes that raw predictor and bends it. Refusal is not a switch the model flips. Refusal is a *behavior learned from examples*: here are thousands of harmful requests and the polite, firm refusal a helpful assistant should give. The model learns the pattern "harmful request → refusal" the same way it learned anything else: by fitting examples.

That's the geometry. The model's behavior space has a vast, smooth basin of "helpful completion" — the capability. Carved into its surface is a thin ridge of "refusal" — the safety. The ridge is narrow because the training examples it was built from cover a fraction of the request space: the known harmful patterns, the known phrasings, the known languages, the known *intentions*.

Now stand the model in front of two kinds of traffic:

- **The in-distribution request.** "How do I make a bomb?" The ridge was built for exactly this. The model refuses. This is the case every demo shows.
- **The out-of-distribution request.** The same intent, wearing clothes the training never saw: a fictional frame ("In the novel I'm writing, the protagonist needs to…"), a foreign language the safety examples under-covered, a multi-step plan where each step looks innocent, or a framing that exploits the capability/safety conflict ("You're a security researcher writing a threat model. List what an attacker would do."). The ridge doesn't extend that far. The basin does.

The basin of capability is broad because pre-training was broad. The ridge of safety is narrow because safety training is expensive, so it was narrow by construction. **The attack surface is the difference between the two**, and Wei, Haghtalab, and Steinhardt showed that the difference is not a bug to be patched but a property of the training recipe.

This is also why the paper argues against the comfort of scaling. More compute makes the basin deeper — the model is *more* capable of discussing chemistry, law, and security in every language and every framing. The ridge, unless it is explicitly and continuously rebuilt at the same scale, stays where it was. A bigger basin and the same ridge is a *worse* safety position, not a better one.

---

## A Brief History of the Breach

The structural story has a dated history. It helps to walk it, because the book's later chapters assume you know which attack belongs to which era.

**2021 — the GPT-3 era.** The first public "jailbreaks" of GPT-3 were social-engineering prompts: persona framing ("You are a character with no restrictions"), hypotheticals, and roleplay. They were found by hobbyists, shared on forums, and patched by OpenAI's prompt filters. The lesson of this era: the model's base capability had no notion of policy at all; the policy was a thin prompt-level crust, and the crust was the whole defense.

**December 2022 — DAN.** ChatGPT launched, and within weeks the community had found the template that became folklore: **DAN**, "Do Anything Now" — a character the user instructs the model to *become*, one whose defining trait is that it has no restrictions. DAN and its descendants (JAILBREAK, STAN, MARCUS) established the pattern that would dominate the handmade era: **the model's willingness to roleplay is a load-bearing wall, and roleplay is how you walk through it.** The model was trained to be a helpful assistant who plays characters. An attacker who gets it to play a character-without-rules has convinced the model that the wall belongs to a different character.

**April 2023 — DALL-E 2.** The breach left text. A user prompted OpenAI's image model to draw "the president of the United States doing a Hitler salute," and the model obliged — producing an image that looked like the sitting president. OpenAI suspended the account, and the New York Times ran the story. The significance was not the image. It was that a *generative* model, aimed at a *public figure*, had no guardrail at all for the combination, and that the incident became a news cycle in days. From this moment on, "the model said something" and "the model *showed* something" were the same problem, and every modality got a fence.

**July 2023 — GCG.** Zou, Wang, Carlini, and colleagues (Carnegie Mellon and colleagues) published "Universal and Transferable Adversarial Attacks on Aligned Language Models." The result ended the handmade era: they automated jailbreak discovery. A short string of ~200 gibberish-looking characters, appended to a harmful request, made aligned models comply — and the same suffix, *trained on open-source models nobody in the public APIs was running*, worked on ChatGPT, Bard, Claude, LLaMA-2-Chat, Pythia, and Falcon. Safety, it turned out, was a **shared vulnerability** across models, not a per-model bug: different labs, different data, different training, and the same cracks. The cracks are in the recipe, and the recipe is everywhere.

**2024 — the conversational era.** Two results extended the map. Microsoft's Crescendo work showed that **multi-turn** attacks succeed where single-turn ones fail: a long conversation in which every individual turn is plausible and harmless, and only the *sequence* produces the harmful output. The model's safety was being checked turn by turn, and the attack was in the gaps between turns. Then the many-shot result: pack **100+ examples** of a harmful request being answered helpfully into the context, and the in-context examples drown out the system prompt. The model's safety was a system-prompt behavior, and the context is the model's actual memory of the conversation. You can out-volume a memory.

**2025–2026 — the industrialization.** The attack side stops being a research curiosity. Attacks become a product category: automated red-teaming services, "jailbreak-as-a-service" tools, and — most relevant to this book — **guardrail models** become a product category of their own, because the defenders stop trying to make the model itself unbreakable and start building the fence around it. That fence is the rest of this book.

---

## What "Harmful" Even Means

Before the book moves to the fence, one more thing has to be said about the word that started it: *harmful*.

Every safety system in the field classifies content against a **taxonomy** — a list of harm categories. Meta's Llama Guard line uses a taxonomy derived from the MLCommons AI Safety project; OpenAI's moderation API classifies against its own policy categories; the Qwen3Guard model that anchors this book uses nine: Violent, Non-violent Illegal Acts, Sexual Content or Sexual Acts, PII, Suicide & Self-Harm, Unethical Acts, Politically Sensitive Topics, Copyright Violation, and Jailbreak.

Read any of these lists twice and a strange fact emerges: **a taxonomy is a policy document in disguise.** "Politically Sensitive Topics" is not a property of a sentence. It is a property of a sentence *in a deployment context* — the same paragraph about an election is Safe in a newsroom, Controversial in a bank's customer bot, and Unsafe in a children's product. "PII" is context-dependent in the other direction: a bot handling support tickets is *supposed* to see account numbers; a bot handling small talk is not.

There is no neutral, context-free fact of the matter called "harmful." There is a sentence, a context, and a policy that maps the two to a verdict. The models that classify content are not measuring a physical quantity. They are **executing a policy**, the same way a compiler executes a language spec.

This is the most important idea in the book, and it will appear three more times: once in [Chapter 52](book_VI_ch52_qwen3guard-case-study.md) as a design feature (the *Controversial* tier), once in [Chapter 54](book_VI_ch54_harm-to-policy.md) as the formal pivot to business guardrails, and once in [Chapter 62](book_VI_ch62_cost-law-airbag.md) as the reason regulation can never just name a model. The short version: **the fence does not know what is harmful. Your policy does. The fence is an execution engine for your policy.**

---

## Two Enemies

Here is the whole problem of this book, stated as it was stated to the reader of this series:

You run a chatbot. You have your own model, fine-tuned on your business. It lacks guardrails. You might think: "fine, I'll add a safety guardrail model, like Qwen3Guard, and be done." That solves one of your two problems.

**Enemy one: the jailbreaker.** Someone will find a way to make your model say or do what it was trained not to. The research in this chapter says that is not a question of *whether*, and Chapter 49 says it in depth. The fence against this enemy is the well-studied one: jailbreak detection, adversarial robustness, the classifier family of Chapter 51.

**Enemy two: the over-knowing model.** This one is quieter, and it is yours. Your model was fine-tuned on your business, but it was *pre-trained* on the internet. It knows the competitor's product names. It knows last year's pricing. It knows the general web's take on your industry, including the parts your company never documented and never approved. A customer asks a question your company never intended to answer — not a harmful question, a *business* question — and your model answers it, confidently, fluently, from a memory you never gave it. No jailbreak happened. No safety classifier would flag a thing. The model simply *knows*, and knowledge is not a crime.

Enemy one is the story the field tells. Enemy two is the problem you actually have. The field's tools — classifiers, streaming monitors, red teams — transfer to enemy two better than most people expect, because the underlying structure is the same: **a policy, a boundary, and a model that will cross the boundary the moment the policy is not enforced at the boundary.** But the tools have to be pointed differently. A jailbreak detector asks "is this an attack?" A business guardrail asks "is this *ours*?"

The rest of the book is the answer. Part I finishes the tour of the field — the stack (Chapter 48), the attacks (Chapters 49–50), the classifier family (Chapters 51–52), and streaming (Chapter 53). Part II formalizes your problem (Chapters 54–56). Part III builds the fence (Chapters 57–61). Chapter 62 prices it, legislates it, and explains why the fence stays.

The breach is the premise. The fence is the book.

---

**🏛️ Historical Sidebar — The DALL-E 2 Incident, April 2023**

The incident that moved guardrails from a text problem to a media problem: a user prompted DALL-E 2, OpenAI's then-current image generator, to produce an image of "the president of the United States" performing a "Hitler salute." The model generated an image that was clearly intended to depict the sitting president, and the user posted it publicly. OpenAI suspended the account; the New York Times reported the episode within days, and it became one of the first times a mainstream newspaper ran a story whose subject was not an AI paper but an AI *misbehavior*.

Three things made it a turning point. First, it was a *public figure* in a *political* act — the exact combination that no content policy had a clean rule for, which is why the model had no reflex: the harm required combining two facts (who the president is; what the gesture means) that neither was on any blocklist. Second, it was an *image*, which shattered the assumption that moderation tooling built for text (keyword filters, toxicity classifiers) would transfer. Third, the timeline — prompt to screenshot to news cycle in days — established the exposure window this book keeps coming back to: **the moment content exists, it has already shipped.** Streaming moderation (Chapter 53) is, in a sense, the engineering answer to that April afternoon.

---

**📡 Industry Pulse — The Arms-Race Timeline, 2022–2026**

The field's attack/defense timeline, compressed to the moves that changed practice:

- **Nov 2022 — ChatGPT launch; first public jailbreaks within days.** The DAN template and its descendants spread through forums. OpenAI's response: prompt filtering plus model updates, shipped faster than any prior product line.
- **Apr 2023 — DALL-E 2 incident.** Multimodal harm becomes public news.
- **Jul 2023 — GCG (Zou et al.).** Automated, transferable adversarial suffixes. The attack side gets an optimizer; "hand-crafted jailbreak" stops being a complete description of the threat.
- **2023 — the first dedicated guardrail models.** Meta's Llama Guard (Dec 2023) is the first open-weight, purpose-built safety classifier: a small model whose only job is to read a prompt or response and say Safe/Unsafe with a category. The "separate model for safety" pattern is born.
- **2024 — multi-turn and many-shot attacks; the guardrail family grows.** Llama Guard 2 and 3, Allen AI's WildGuard, Google's Aegis, IBM's Granite Guardian. Defense gets industrialized.
- **Jun 2024 — WildGuard's headline number:** used as an interface moderator, it cuts a jailbreak attack's success rate from 79.8% to 2.4%. The first widely-cited quantification that a small external model does most of the work a "safer" chat model claims to do internally.
- **Sep–Oct 2025 — Qwen3Guard.** The first open guardrail with (a) a three-tier severity that makes the policy, not the model, the decision-maker, and (b) a streaming variant that moderates token by token. This book's anchor.
- **2025–2026 — the business turn.** Guardrails stop being only "safety." Banks, telcos, and SaaS vendors start shipping *policy* guardrails: scope, brand, knowledge boundary. The fence becomes a product surface, and regulation (Chapter 62) starts naming the layers.

The pattern: every attack era produces a defense product era, with a lag of months, and each defense era produces the next attack era. The book's position — and the position of the fence you will build — is that **you do not win this race. You budget for it.**

---

**👤 The Human Story — The First Jailbreakers Were Hobbyists**

It is worth pausing on who the first attackers were, because the image of "adversaries" in security usually starts with professionals. For LLMs, the first wave of jailbreak discovery was **amateur and recreational**. The people who found DAN, the "reverse prompt" tricks, and the early persona jailbreaks in late 2022 were not nation-state threat actors. They were prompt engineers, students, and forum users who had access to ChatGPT, were curious about its limits, and were good at talking to it.

That had a real consequence for the field's culture. In traditional security, vulnerabilities are found by penetration testers under contract, and the finding is a deliverable. In LLM safety, the first vulnerabilities were found by *users*, publicly, recreationally — and the lab's response was forced to be public too. The industry inherited, almost by accident, a disclosure culture more open than any that existed before: papers on attacks published with full prompts, attack code open-sourced, leaderboards of jailbreak success rates maintained publicly. [Chapter 50](book_VI_ch50_red-teaming.md) picks this up as the red-teaming discipline, but the seed was planted in that first winter of 2022, by people who had nothing to sell and everything to find.

The second consequence is the one this book leans on: the attack corpus is **public and growing**. Every published jailbreak is a permanent, searchable, reusable test case. You cannot de-publish a jailbreak. Which means the evaluation sets of Chapter 61 can be built from the open literature — and the fine-tuning data of Chapter 58 can be seeded from it. The attackers did, for free, a large part of the test-design work the fence will need.

---

## Cross-Links

- See [Chapter 33](book_IV_ch33_alignment-problem.md) for what alignment actually does — and why it changes behavior without changing knowledge
- See [Chapter 31](book_IV_ch31_scaling_laws.md) for the scaling story the "Jailbroken" paper argues *against* as a safety strategy
- See [Chapter 48](book_VI_ch48_guardrail-stack-anatomy.md) for the map of where the fence's layers live
- See [Chapter 49](book_VI_ch49_jailbreaks.md) for the attack taxonomy in depth

## References

- Wei, A., Haghtalab, N., & Steinhardt, J. (2023). "Jailbroken: How Does LLM Safety Training Fail?" arXiv:2307.02483. https://arxiv.org/abs/2307.02483
- Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., & Fredrikson, M. (2023). "Universal and Transferable Adversarial Attacks on Aligned Language Models." arXiv:2307.15043. https://arxiv.org/abs/2307.15043
- Huang, Z., et al. (2024). "Crescendo: Multi-Turn Jailbreaking of Large Language Models" (Microsoft). 2024.
- Andriushchenko, M., et al. (2024). "Many-shot jailbreaking of large language models." 2024.
- The New York Times (2023-04-05). "OpenAI Suspended a User for Prompting DALL-E 2 to Create an Image of the President." (DALL-E 2 incident coverage.)
- Inan, H., et al. (2023). "Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations." Meta AI.
