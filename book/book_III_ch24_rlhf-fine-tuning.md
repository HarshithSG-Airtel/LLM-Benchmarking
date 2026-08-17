# Chapter 24: RLHF and Fine-Tuning

---

## How Models Learn to Be "Helpful"

Large language models start as raw autocompleters. Given the first half of a sentence, they predict the second half. Given a prompt, they continue the text. They're good at pattern completion, not helpfulness.

RLHF (Reinforcement Learning from Human Feedback) teaches models to be helpful, harmless, and honest. It's the post-training process that turns a raw language model into a chat assistant.

---

## The Three Phases

**Phase 1: Pre-training.** The foundation model is trained on trillions of tokens of internet text. It learns language, facts, reasoning patterns. It's a powerful autocompleter with no notion of helpfulness.

**Phase 2: SFT (Supervised Fine-Tuning).** The model is fine-tuned on high-quality conversation data. Human annotators write prompts and responses. The model learns the format of conversations.

**Phase 3: RLHF.** The model is optimized with reinforcement learning. A reward model scores responses. The RL agent (the policy model) adjusts to maximize reward. The result: responses that humans prefer.

---

## How RLHF Works

The RLHF process has two training loops:

**Reward model training:** Collect paired responses (good response, bad response). Train a model to score responses. The reward model learns what humans prefer.

**PPO optimization:** Use the Proximal Policy Optimization algorithm. The policy model generates responses. The reward model scores them. PPO adjusts the policy to maximize reward. A KL-divergence penalty prevents the model from diverging too far from the SFT baseline.

```
Loss_PPO = -E[reward] + β * KL(policy || SFT_baseline)
```

The KL penalty is critical. Without it, the model would learn to generate responses that game the reward model. With it, the model stays close to the SFT baseline while optimizing for preference.

---

## DPO, ORPO: RLHF Alternatives

RLHF is complex. It requires training a reward model, a policy model, and running PPO. It's expensive, fragile, and hard to tune.

**DPO (Direct Preference Optimization)** eliminates the reward model. Instead of training a separate reward model and optimizing with PPO, DPO directly optimizes the policy on preference pairs. It's simpler, cheaper, and more stable. The tradeoff: it may not achieve the same peak quality as well-tuned RLHF.

**ORPO (Odds Ratio Preference Optimization)** further simplifies DPO. It uses a single model that both generates and scores responses. No separate reward model, no PPO. Just one model, one training pass.

The RLHF alternatives are important because they democratize alignment. RLHF requires significant compute and expertise. DPO and ORPO are more accessible.

---

## LoRA and QLoRA

LoRA (Low-Rank Adaptation) adapts a large model by training only a small set of additional parameters. Instead of fine-tuning all 35 billion parameters, LoRA trains two small matrices (B × r and d_in × r) and adds them to the weight computation:

```
W_adapted = W_frozen + B × A
```

For rank r=16, LoRA trains ~100K parameters instead of 35 billion. 0.0003% of the original parameter count. The quality is comparable to full fine-tuning for many tasks.

QLoRA extends LoRA to 4-bit quantized models (Chapter 14). The base model is quantized to INT4. The LoRA adapters are trained in BF16. The result: fine-tuning a 35B model on a single 24GB GPU.

---

## Why This Matters for Benchmarks

Each training phase affects benchmark results differently:

- **Pre-training:** Affects knowledge benchmarks (MMLU-Pro, GPQA) and long-context benchmarks (attention capacity, positional encoding quality).
- **SFT:** Affects instruction-following benchmarks and chat-format benchmarks.
- **RLHF:** Affects preference-based evaluations (Chatbot Arena Elo). May negatively affect factual benchmarks (models that refuse to answer controversial questions).

The RLHF effect on benchmarks is real: models after RLHF often score lower on MMLU (they refuse to answer some questions) but higher on Chatbot Arena (they follow instructions better). The benchmark landscape shifts when you apply RLHF.

---

**📡 Industry Pulse — The R1 Moment**

DeepSeek R1 (2025) changed the RLHF conversation. R1 used reinforcement learning with process verification — the model generates step-by-step reasoning, and a verifier checks each step. The result: a model that reasons better than expected, with less reliance on traditional RLHF.

This is a fundamental shift. Instead of optimizing for "does the user like this response?", the model optimizes for "is this reasoning step correct?" The quality improvement is significant, especially for math and logic benchmarks.

---

**👤 The Human Story — The RLHF Labelers**

Behind every "helpful" assistant is an army of human labelers. These are real people who sit at computers comparing model outputs and choosing the better one. They work for companies like Scale AI, Outlier, and Remotasks. They're in Kenya, Philippines, Ghana, and the US.

The work is grueling: hundreds of comparisons per day, strict quality guidelines, complex edge cases. One labeler described it as "choosing between a 7/10 answer and a 9/10 answer, 500 times a day."

The quality of labeling directly affects model quality. Better labelers → better reward model → better aligned model. But the labeling workforce is invisible to end users. Nobody talks about the humans behind the RLHF. They're the ghost workers of the AI industry.

---

**🕳️ Technical Rabbit Hole — PPO: From Research to Alignment**

PPO (Proximal Policy Optimization) was created by OpenAI in 2017 for robot control and game playing. It's a reinforcement learning algorithm that avoids the instability of earlier methods (TRPO, DQN) by clipping the policy ratio.

The clip prevents the policy from taking too large a step:
```
L_CLIP = min(ratio * advantage, clip(ratio, 1-ε, 1+ε) * advantage)
```

PPO works because it balances exploration (try new policies) with stability (don't change too much too fast). For RLHF, PPO is the optimization engine. The model explores different response strategies. The reward model provides the advantage (is this response better or worse?). PPO clips the update so the model doesn't diverge into reward hacking.

PPO was designed for robot control in 2017. By 2022, it was tuning the world's most powerful language models. The same algorithm that teaches robots to walk teaches LLMs to be helpful.

---

## What Comes Next

Chapter 25 covers the cloud GPU economy — how much AI infrastructure costs, why quantization is an economic decision, and who can afford to train models. Chapter 26 covers the open-source vs proprietary divide. Then Book IV begins.

---

## References

- RLHF — Ouyang et al. (2022), "Training Language Models to Follow Instructions with Human Feedback"
- PPO — Schulman et al. (2017), "Proximal Policy Optimization Algorithms"
- DPO — Rafailov et al. (2023), "Direct Preference Optimization"
- LoRA — Hu et al. (2021), "LoRA: Low-Rank Adaptation of Large Language Models"
- QLoRA — Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
- DeepSeek R1 technical report (2025)
- SESSION_CONTEXT.md — MLflow experiment configuration
- Chapter 14 — QLoRA and 4-bit fine-tuning
