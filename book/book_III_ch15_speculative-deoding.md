# Chapter 15: Speculative Decoding — Writing Ahead of the Model

---

## The Sequential Wall

Autoregressive generation is inherently sequential. Token T+1 depends on tokens 1 through T. You can't compute T+1 until T is done. You can't compute T+2 until T+1 is done. Every token waits for the previous token.

This sequential dependency is a fundamental bottleneck. Modern GPUs are massively parallel. A single H100 has 132 TFLOPs of compute. But during autoregressive generation, only a fraction of those FLOPs are used — because the generation step processes only one new token at a time.

TPOT (Time Per Output Token) on our setup:
- At 1 req/s: 14.3 ms
- At 32 req/s: 34.2 ms

Even at low load, each token takes 14 milliseconds. For a 1,000-token response, that's 14 seconds. Of which 13 seconds are the model waiting for the previous token.

Speculative decoding attacks this bottleneck. Instead of waiting for the model to generate one token at a time, it drafts multiple tokens ahead, then verifies them in parallel.

---

## How Speculative Decoding Works

The basic algorithm:

1. **Draft:** A small, fast model (the "draft model") generates K tokens ahead of the main model.
2. **Verify:** The main model computes attention for all K drafted tokens simultaneously, checking whether each one matches what it would have generated.
3. **Accept or reject:** Tokens that match are accepted. The first mismatched token triggers a retry — the main model generates that token itself, and the draft restarts.

The key insight: token verification is parallel. The main model processes K tokens at once, computing forward through the entire draft. If the draft agrees with the main model for all K tokens, you get K tokens for the price of one main-model forward pass plus one draft-model forward pass. That's K× speedup.

The tradeoff: if the draft is bad (low acceptance rate), you pay for the draft without getting any tokens. The net speedup depends on the acceptance rate.

```
Speedup = 1 + acceptance_rate × (K - 1)
```

If K = 5 and acceptance rate = 80%, speedup = 1 + 0.8 × 4 = 4.2×. If acceptance rate drops to 50%, speedup = 1 + 0.5 × 4 = 3×.

In practice, acceptance rates for good draft models are 60-80%, giving 2-3× speedup. Not 5×, but still significant.

---

## Medusa: Multi-Head Prediction

Medusa (Kumar et al., 2023) eliminates the draft model entirely. Instead of using a separate small model, Medusa adds multiple "prediction heads" to the same model. Each head predicts the next token from the current position. Head 1 predicts token T+1. Head 2 predicts token T+2. Head 3 predicts token T+3. And so on.

All heads share the same backbone transformer and the same KV-cache. The additional computation is just a few linear layers (one per head). The overhead is negligible compared to the backbone.

Medusa's speedup is 1.4–2.4× without any additional fine-tuning. With fine-tuning (tracing with self-correcting loss), it reaches 2–3×. This makes Medusa attractive because it requires no changes to the main model — just add heads.

---

## EAGLE: Training for Rejection Sampling

EAGLE (Xiao et al., 2024) trains a small draft model specifically for high acceptance rates. The training loss isn't cross-entropy on the correct next token — it's a "rejection loss" that rewards the draft model for generating tokens that the main model would accept.

EAGLE's draft model is much smaller than the main model (1/5 the parameters). It's fast to run. The acceptance rate is higher than with an untrained draft model. Speedup: 2–2.5× on 7B models, 1.5–2× on 70B models.

The scaling law for speculative decoding is counterintuitive: larger models benefit less. When the main model is 70B, it's very confident in its outputs. The draft model (which is small) has a harder time guessing what the confident main model will generate. Acceptance rates drop. Speedup drops.

---

## Assisted Generation

Assisted generation is vLLM's implementation of speculative decoding using a different small model. The user provides a draft model (smaller than the main model). vLLM uses it to draft tokens ahead, then verifies with the main model.

The API:
```
vllm serve main_model --speculative-model draft_model --num-speculative-tokens 5
```

vLLM handles the scheduling, KV-cache management, and verification automatically. It's transparent to the caller — you call the API, get tokens, and the speedup is free.

Our setup doesn't use assisted generation. HELMET's 8-sample recall runs are short enough that the overhead of speculative decoding isn't worth it. But for long-form generation tasks (summarization, long QA), speculative decoding would significantly reduce generation time.

---

## Why This Matters for Benchmarks

Benchmark throughput is measured in requests per second. Speculative decoding increases throughput by reducing token generation time. Our TTFT benchmark results (SESSION_CONTEXT.md) show throughput dropping from 6839 tok/s to 1869 tok/s at 32 req/s. With speculative decoding, that drop would be less severe — the generation steps are faster, leaving more GPU time for prefill.

But speculative decoding adds complexity. The KV-cache management becomes more complex (you cache draft tokens until they're accepted or rejected). The scheduler becomes more complex (it needs to coordinate draft and verify phases). The error handling becomes more complex (what if the draft model crashes?).

For our benchmarking setup, simplicity wins. No speculative decoding, no draft models, no complexity. Direct generation, one token at a time, measured accurately.

---

**🔮 Future Speculation — Multi-Token Prediction: The Next Evolution**

DeepSeek V3 (2025) introduced multi-token prediction: during training, each layer predicts not just the next token but also the next-3-tokens, next-5-tokens, etc. The model learns to predict multiple tokens ahead, similar to Medusa but integrated into the backbone training rather than added as post-training heads.

This is the evolution of speculative decoding: instead of adding a draft model or extra heads, the model itself predicts ahead. During inference, the model generates multiple tokens per forward pass. No separate draft model. No additional heads. The speedup is built into the architecture.

Multi-token prediction achieves 2.5–3.5× speedup on 70B models. This is faster than speculative decoding with Medusa or EAGLE, and at higher scale. It's becoming the standard for new model architectures.

Our benchmarking setup would benefit enormously from this. The 14.3 ms/token TPOT would halve, reducing HELMET generation from 2.8 seconds to 1.4 seconds. But for accuracy evaluation, the wall-clock time matters less than the correctness of the results. And speculative decoding preserves correctness — the tokens are verified by the main model before being accepted.

---

**📊 Real-World Numbers — Speculative Decoding Speedups**

| Method | Draft Model | K (draft tokens) | Acceptance Rate | Speedup | Notes |
|--------|-------------|-------------------|----------------|---------|-------|
| Medusa | None (heads) | 4 | 65-80% | 1.4-2.4× | No additional model needed |
| EAGLE 1 | 1/5 main size | 5 | 70-85% | 2-2.5× (7B) | Requires training draft |
| EAGLE 2 | 1/5 main size | 5 | 75-90% | 2.4-3× | Improved training |
| Assisted (vLLM) | User-provided | 5 | 60-75% | 1.5-2× | Flexible, any model |
| Multi-token (DeepSeek V3) | N/A | 5 | N/A | 2.5-3.5× | Built into architecture |

**Our setup:** No speculative decoding active. If enabled with Medusa on `Ornith-1.0-35B`, expected speedup ~1.8× (conservative estimate for 35B model). HELMET generation time drops from 2.8s to 1.6s.

---

**🕳️ Technical Rabbit Hole — Rejection Sampling: From Bayesian Stats to LMs**

Rejection sampling is a Monte Carlo technique for generating samples from a target distribution when you can only evaluate it up to a constant. You propose samples from a proposal distribution q(x), then accept each proposal with probability p(x)/M·q(x), where M ≥ max(p(x)/q(x)).

Speculative decoding is rejection sampling. The draft model is the proposal distribution. The main model is the target distribution. Each drafted token is proposed. The probability of acceptance is `min(1, P_main(token)/P_draft(token))`. In practice, the main model computes the exact probability for the drafted token, and accepts it if it's high enough.

The connection is deep: speculative decoding is a probabilistic sampling algorithm disguised as a generation optimization. The draft model doesn't need to match the main model exactly — it just needs to be correlated. High correlation = high acceptance rate = high speedup.

---

## What Comes Next

Chapter 16 dives into vLLM's architecture — the engine, scheduler, worker, and model runner that power our benchmark server. Chapter 17 covers the inference infrastructure trio: HuggingFace, vLLM, and TGI.

---

## References

- Medusa — Kumar et al. (2023), "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decision Heads"
- EAGLE — Xiao et al. (2024), "EAGLE: Speculative Sampling Requires Rethinking Forward Verifier"
- vLLM Assisted Generation documentation — docs.vllm.ai
- DeepSeek V3 technical report — DeepSeek (2025)
- SESSION_CONTEXT.md — TTFT/throughput results
- Chapter 13 — KV-cache and PagedAttention
